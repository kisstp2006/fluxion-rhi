// SPDX-License-Identifier: MIT OR Apache-2.0
<*
 Fluxion RHI for C3: one way to draw over OpenGL, OpenGL ES, WebGL, Direct3D
 11 and 12 and Vulkan, through the C core (../fluxion_rhi.h). Link
 fluxion_rhi_static (`zig build native`) and, on Windows, kernel32; or the
 shared fluxion_rhi.

 ```c3
 import fluxion::rhi;

 rhi::Device device = rhi::open(&&(rhi::DeviceDesc){ .backend = rhi::Backend.D3D11 })!;
 defer device.close();
 rhi::Surface surface = device.create_surface(&&(rhi::SurfaceDesc){ .native_window = hwnd })!;
 rhi::PassDesc pass = rhi::pass_to_surface(surface);
 rhi::Command[*] frame = { rhi::begin_pass(&pass), rhi::draw(3), rhi::end_pass() };
 device.begin();
 device.record(&frame);
 device.submit()!;
 device.present(surface)!;
 ```

 A frame is best recorded as one array of Commands handed over in one call;
 the cmd_ methods are there for a few. Handles are eight bytes and zero is
 none. A device is used from the thread that opened it.
*>
module fluxion::rhi;

const uint ABI_VERSION = 10;
const usz MAX_COLOR_ATTACHMENTS = 8;
const usz MAX_VERTEX_BUFFERS = 32;
const usz MAX_TEXTURE_SLOTS = 16;
const usz MAX_STORAGE_BUFFERS = 8;
const usz MAX_STORAGE_TEXTURES = 4;
const usz MAX_TIMESTAMPS = 32;
const uint MAX_UNIFORM_RANGE = 65536;
const uint FULL_MIPS = 0xFFFF_FFFF;
const usz MAX_NAME = 40;

constset Result : inline CInt
{
	OK = 0,
	UNSUPPORTED = 1,
	NO_DEVICE = 2,
	DEVICE_LOST = 3,
	SHADER_FAILED = 4,
	PIPELINE_FAILED = 5,
	INVALID_HANDLE = 6,
	INVALID_ARGUMENT = 7,
	FAILED = 8,
	OUT_OF_MEMORY = 9,
}

excuse UNSUPPORTED, NO_DEVICE, DEVICE_LOST, SHADER_FAILED, PIPELINE_FAILED, INVALID_HANDLE, INVALID_ARGUMENT, FAILED, OUT_OF_MEMORY;

<* The fault for a result that is not OK. *>
fn fault result_fault(Result result)
{
	switch (result)
	{
		case Result.UNSUPPORTED: return UNSUPPORTED;
		case Result.NO_DEVICE: return NO_DEVICE;
		case Result.DEVICE_LOST: return DEVICE_LOST;
		case Result.SHADER_FAILED: return SHADER_FAILED;
		case Result.PIPELINE_FAILED: return PIPELINE_FAILED;
		case Result.INVALID_HANDLE: return INVALID_HANDLE;
		case Result.INVALID_ARGUMENT: return INVALID_ARGUMENT;
		case Result.OUT_OF_MEMORY: return OUT_OF_MEMORY;
		default: return FAILED;
	}
}

fn void? check(Result result)
{
	if (result != Result.OK) return result_fault(result)~;
}

<* AUTO only in a DeviceDesc: Direct3D 11 on Windows, OpenGL where hooks are given, WebGL in a browser. *>
constset Backend : inline CInt { AUTO = 0, NONE = 1, GL = 2, GLES = 3, D3D11 = 4, D3D12 = 5, WEBGL = 6, VULKAN = 7, OTHER = 8 }
<* OpenGL's clip space (depth -1..1) or Direct3D's (0..1, Vulkan's too). *>
constset Clip : inline CInt { GL = 0, D3D = 1 }

// Handles: a generation inside, zero is none.
typedef Buffer = ulong;
typedef Texture = ulong;
typedef Sampler = ulong;
typedef Shader = ulong;
typedef Pipeline = ulong;
typedef Surface = ulong;
typedef Bindless = ulong;
typedef RayMesh = ulong;
typedef RayScene = ulong;
<* A point in a queue's work: its queue in the top byte, the queue's value below; zero waits for nothing. *>
typedef Fence = ulong;
<* How far a device was given work: Device.point_now. Zeros are always passed. *>
struct Point { ulong[2] values; }
<* A buffer's bytes on their way back to the CPU. *>
typedef Readback = ulong;
<* A number that grows, which two programs see. *>
typedef SharedFence = ulong;
typedef Device = void*;

// --- Formats ------------------------------------------------------------------

constset Format : inline CInt
{
	NONE = 0,
	R8_UNORM, RG8_UNORM, RGBA8_UNORM, RGBA8_UNORM_SRGB, BGRA8_UNORM, BGRA8_UNORM_SRGB,
	R16_FLOAT, RG16_FLOAT, RGBA16_FLOAT, R32_FLOAT, RG32_FLOAT, RGBA32_FLOAT,
	RGB10A2_UNORM, RG11B10_FLOAT,
	DEPTH16_UNORM, DEPTH24_STENCIL8, DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8,
	BC1_RGBA_UNORM, BC1_RGBA_UNORM_SRGB, BC3_RGBA_UNORM, BC3_RGBA_UNORM_SRGB, BC4_R_UNORM, BC5_RG_UNORM,
	BC6H_RGB_UFLOAT, BC7_RGBA_UNORM, BC7_RGBA_UNORM_SRGB,
	ETC2_RGB8_UNORM, ETC2_RGB8_UNORM_SRGB, ETC2_RGBA8_UNORM, ETC2_RGBA8_UNORM_SRGB,
	ASTC_4X4_UNORM, ASTC_4X4_UNORM_SRGB, ASTC_6X6_UNORM, ASTC_6X6_UNORM_SRGB, ASTC_8X8_UNORM, ASTC_8X8_UNORM_SRGB,
	R8_UINT, // read with Load or written by shaders; never filtered, blended or drawn into
	COUNT,
}

<* A format's block: one texel, or 4x4 (6x6, 8x8) compressed. *>
struct FormatInfo
{
	char block_bytes, block_width, block_height, channels;
	bool is_float, srgb, depth, stencil;
}

extern fn FormatInfo* format_describe(Format format) @cname("fx_rhi_format_describe");
extern fn bool format_is_compressed(Format format) @cname("fx_rhi_format_is_compressed");
extern fn usz format_row_bytes(Format format, uint width) @cname("fx_rhi_format_row_bytes");
extern fn uint format_row_count(Format format, uint height) @cname("fx_rhi_format_row_count");
extern fn usz format_image_bytes(Format format, uint width, uint height) @cname("fx_rhi_format_image_bytes");
extern fn uint mip_extent(uint size, uint level) @cname("fx_rhi_mip_extent");
extern fn uint full_mip_count(uint width, uint height, uint depth) @cname("fx_rhi_full_mip_count");

// --- Resources ----------------------------------------------------------------

constset BufferKind : inline CInt { VERTEX = 0, INDEX = 1, UNIFORM = 2, STORAGE = 3 }
<* What else a buffer is, besides its kind: written by shaders, read as indirect arguments, built from into ray meshes and scenes. *>
constset BufferUsage : inline uint { STORAGE = 1, INDIRECT = 2, RAYS = 4 }

struct BufferDesc
{
	BufferKind kind;
	uint usage;
	bool dynamic;
	usz size;
	void* data;
	usz data_size;
	ZString label;
}

constset Dimension : inline CInt { D2 = 0, CUBE = 1, D3 = 2, D2_ARRAY = 3 }
<*
 Zero is SAMPLED. STORAGE: shaders write it, a level at a time, where the format's support says so.
 SHADING_RATE: a pass's shading_rate, with Feature.SHADING_RATE; R8_UINT, D2, one level, one sample.
*>
constset Usage : inline uint { SAMPLED = 1, RENDER_TARGET = 2, STORAGE = 4, SHADING_RATE = 8 }

struct TextureDesc
{
	Dimension dimension;
	uint width, height;
	uint depth_or_layers;
	uint mip_levels;
	uint samples;
	Format format;
	uint usage;
	void* data;
	usz data_size;
	usz row_pitch;
	float[4] clear_color;
	ZString label;
}

struct TextureInfo
{
	Dimension dimension;
	uint width, height, depth_or_layers, mip_levels, samples;
	Format format;
	uint usage;
}

struct Subresource { uint mip, layer; }
<* A box in one level; a zero size runs to the level's edge. *>
struct TextureRegion { uint mip, x, y, z, width, height, depth; }

constset Filter : inline CInt { LINEAR = 0, NEAREST = 1 }
constset MipFilter : inline CInt { NONE = 0, NEAREST = 1, LINEAR = 2 }
constset Wrap : inline CInt { CLAMP = 0, REPEAT = 1, MIRROR = 2, BORDER = 3 }
constset BorderColor : inline CInt { TRANSPARENT_BLACK = 0, OPAQUE_BLACK = 1, OPAQUE_WHITE = 2 }
<* DEFAULT: a sampler that does not compare, a depth test of LESS. *>
constset Compare : inline CInt { DEFAULT = 0, NEVER, LESS, EQUAL, LESS_EQUAL, GREATER, NOT_EQUAL, GREATER_EQUAL, ALWAYS }

struct SamplerDesc
{
	Filter min_filter, mag_filter;
	MipFilter mip_filter;
	Wrap wrap_u, wrap_v, wrap_w;
	uint max_anisotropy;
	Compare compare;
	BorderColor border;
	float lod_min, lod_max, lod_bias;
}

// --- Shaders and pipelines ----------------------------------------------------

struct ShaderSource { ZString vertex, fragment, compute, task, mesh; }
struct ShaderWords
{
	uint* vertex;
	usz vertex_count;
	uint* fragment;
	usz fragment_count;
	uint* compute;
	usz compute_count;
	uint* task;
	usz task_count;
	uint* mesh;
	usz mesh_count;
}
<* Compiled already: DXIL, which Direct3D 12 needs for task and mesh stages. *>
struct ShaderBytes
{
	void* vertex;
	usz vertex_size;
	void* fragment;
	usz fragment_size;
	void* compute;
	usz compute_size;
	void* task;
	usz task_size;
	void* mesh;
	usz mesh_size;
}

<* Every language a program has its stages in; each backend takes its own. *>
struct ShaderDesc
{
	ShaderSource glsl, glsl_es, hlsl;
	ShaderWords spirv;
	ShaderBytes dxil;
	ZString label;
	HlslOptimization hlsl_optimization;
}

constset Stage : inline uint { VERTEX = 1, FRAGMENT = 2, COMPUTE = 4, TASK = 8, MESH = 16 }
<* Every stage a shader has, in any of its languages (Stage bits). *>
extern fn uint shader_stages(ShaderDesc* desc) @cname("fx_rhi_shader_stages");

constset VertexFormat : inline CInt { FLOAT = 0, FLOAT2, FLOAT3, FLOAT4, UBYTE4_NORM, UBYTE4, UINT, INT }
extern fn uint vertex_format_size(VertexFormat format) @cname("fx_rhi_vertex_format_size");

constset IndexFormat : inline CInt { U16 = 0, U32 = 1 }
constset Topology : inline CInt { TRIANGLES = 0, TRIANGLE_STRIP, LINES, LINE_STRIP, POINTS }
constset VertexStep : inline CInt { PER_VERTEX = 0, PER_INSTANCE = 1 }

struct VertexBufferLayout { uint stride; VertexStep step; }
struct VertexAttribute { uint location; VertexFormat format; uint offset, buffer; }

constset BlendFactor : inline CInt
{
	ZERO = 0, ONE, SRC_COLOR, ONE_MINUS_SRC_COLOR, SRC_ALPHA, ONE_MINUS_SRC_ALPHA,
	DST_COLOR, ONE_MINUS_DST_COLOR, DST_ALPHA, ONE_MINUS_DST_ALPHA,
}
constset BlendOp : inline CInt { ADD = 0, SUBTRACT, REVERSE_SUBTRACT, MIN, MAX }

struct BlendState
{
	bool enabled;
	BlendFactor src_rgb, dst_rgb;
	BlendOp op_rgb;
	BlendFactor src_alpha, dst_alpha;
	BlendOp op_alpha;
}

const BlendState BLEND_ALPHA = { true, BlendFactor.SRC_ALPHA, BlendFactor.ONE_MINUS_SRC_ALPHA, BlendOp.ADD, BlendFactor.ONE, BlendFactor.ONE_MINUS_SRC_ALPHA, BlendOp.ADD };
const BlendState BLEND_PREMULTIPLIED = { true, BlendFactor.ONE, BlendFactor.ONE_MINUS_SRC_ALPHA, BlendOp.ADD, BlendFactor.ONE, BlendFactor.ONE_MINUS_SRC_ALPHA, BlendOp.ADD };
const BlendState BLEND_ADDITIVE = { true, BlendFactor.SRC_ALPHA, BlendFactor.ONE, BlendOp.ADD, BlendFactor.ONE, BlendFactor.ONE, BlendOp.ADD };

struct DepthState
{
	bool test, write;
	Compare compare;
	int bias;
	float slope_bias;
}

constset Cull : inline CInt { NONE = 0, BACK = 1, FRONT = 2 }
constset FrontFace : inline CInt { CCW = 0, CW = 1 }

struct PipelineDesc
{
	Shader shader;
	VertexAttribute* attributes;
	uint attribute_count;
	VertexBufferLayout* buffers;
	uint buffer_count;
	Topology topology;
	BlendState blend;
	DepthState depth;
	Cull cull;
	FrontFace front_face;
	<* Uniform block and texture names in slot order, for OpenGL and WebGL. *>
	ZString* uniform_blocks;
	uint uniform_block_count;
	ZString* textures;
	uint texture_count;
	Format[MAX_COLOR_ATTACHMENTS] color_formats;
	Format depth_format;
	uint samples;
	ZString label;
}

struct ComputePipelineDesc
{
	Shader shader;
	ZString label;
}

// --- Bindless tables ----------------------------------------------------------

<* Textures and samplers a shader picks by index: space 1 in HLSL, set 3 in SPIR-V. *>
struct BindlessDesc
{
	uint textures, samplers;
	ZString label;
}

// --- Rays ---------------------------------------------------------------------

<* A run of a ray mesh's indices, three a triangle, first_vertex added to each: solid, or cut out, where a shader
   decides on every triangle met. *>
struct RayRange
{
	uint first_index, index_count, first_vertex;
	bool cut_out;
}

<* REFITTABLE when its vertices moved, FAST_BUILD built faster and traced slower, COMPACTABLE into less memory. A
   scene's are FAST_BUILD or none. *>
constset RayFlags : inline uint { REFITTABLE = 1, FAST_BUILD = 2, COMPACTABLE = 4 }

<* A ray mesh's shape, which every build of it has. *>
struct RayMeshDesc
{
	RayRange* ranges;
	uint range_count;
	<* Bytes from one position, three floats, to the next; zero is 12. *>
	uint vertex_stride;
	uint vertex_count;
	IndexFormat index_format;
	RayFlags flags;
	ZString label;
}

struct RaySceneDesc
{
	<* The most instances a build puts in it. *>
	uint capacity;
	RayFlags flags;
	ZString label;
}

const uint MAX_RAY_INSTANCES = 1 << 24;
const uint MAX_RAY_TRIANGLES = 1 << 29;

<* What an instance changes of its mesh: sides no ray culls, the counter-clockwise side the front, every range solid or cut out. *>
constset RayInstanceFlags : inline char { BOTH_SIDES = 1, FRONT_CCW = 2, SOLID = 4, CUT_OUT = 8 }

<* One instance in the buffer a ray scene is built from, 64 bytes; a shader may write it too. *>
struct RayInstance
{
	<* Mesh to scene: three rows, a row's last its place. *>
	float[4][3] transform;
	bitstruct : uint
	{
		<* The caller's own, read at a hit. *>
		uint number : 0..23;
		<* Met by a ray whose mask shares a bit; zero is never met. *>
		char mask : 24..31;
	}
	bitstruct : uint
	{
		<* For shader tables, which nothing here has: zero. *>
		uint table_offset : 0..23;
		<* RayInstanceFlags. *>
		char flags : 24..31;
	}
	<* A RayInfo's address; zero is no mesh, never met. *>
	ulong mesh;
}

<* A ray mesh or scene as it is now. *>
struct RayInfo
{
	<* On the GPU: what an instance's mesh is. *>
	ulong address;
	ulong bytes;
	<* What a compactable mesh would take: zero until the GPU has said, bytes once compacted. *>
	ulong compacted_bytes;
}

// --- Passes -------------------------------------------------------------------

struct Viewport { float x, y, width, height, min_depth, max_depth; }
struct Rect { int x, y; uint width, height; }

constset LoadOp : inline CInt { CLEAR = 0, KEEP = 1, DONT_CARE = 2 }

<* Into a texture or a surface, resolved into one of the two if multisampled. *>
struct ColorAttachment
{
	Texture texture;
	Surface surface;
	uint mip_level, layer;
	LoadOp load;
	float[4] clear_color;
	Texture resolve_texture;
	Surface resolve_surface;
}

struct DepthAttachment
{
	Texture texture;
	uint mip_level, layer;
	LoadOp load;
	float clear_depth;
	char clear_stencil;
}

<*
 How many pixels, width by height, one run of the fragment shader colours: a texel of a shading rate
 picture, as the APIs read it. Limits.shading_rates says which a device has.
*>
constset ShadingRate : inline char
{
	SHADE_1X1 = 0, SHADE_1X2 = 1,
	SHADE_2X1 = 4, SHADE_2X2 = 5, SHADE_2X4 = 6,
	SHADE_4X2 = 9, SHADE_4X4 = 10,
}

struct PassDesc
{
	uint color_count;
	ColorAttachment[MAX_COLOR_ATTACHMENTS] colors;
	DepthAttachment depth;
	<*
	 None: every pixel is shaded. Otherwise a Usage.SHADING_RATE texture, in READ, with a ShadingRate for
	 every tile of Limits.shading_rate_tile pixels a side of the target; it alone sets the rate of the pass's
	 draws, and only of this pass's. Depth and coverage stay a pixel's own; a multisampled target may be
	 shaded finer than the picture says, and its depth differ in the last bits from that of a pass
	 with none. A discard throws away all the pixels its run of the shader colours, and a depth the shader
	 writes is either all of theirs or turns the coarse rates off, as the card has it.
	*>
	Texture shading_rate;
}

fn ColorAttachment color_to_texture(Texture texture) => { .texture = texture, .clear_color = { 0, 0, 0, 1 } };
fn ColorAttachment color_to_surface(Surface surface) => { .surface = surface, .clear_color = { 0, 0, 0, 1 } };
fn DepthAttachment depth_to(Texture texture) => { .texture = texture, .clear_depth = 1 };
fn Viewport viewport_of(float width, float height) => { 0, 0, width, height, 0, 1 };
fn PassDesc pass_to_texture(Texture texture) => { .color_count = 1, .colors[0] = color_to_texture(texture) };
fn PassDesc pass_to_surface(Surface surface) => { .color_count = 1, .colors[0] = color_to_surface(surface) };

// --- Surfaces and opening a device --------------------------------------------

<* ENABLED waits for the display, DISABLED never, ADAPTIVE unless late, MAILBOX replaces a frame not shown. *>
constset PresentMode : inline CInt { ENABLED = 0, DISABLED = 1, ADAPTIVE = 2, MAILBOX = 3 }
<* SRGB in eight bits; SCRGB linear in half floats; HDR10 PQ-encoded in ten bits. *>
constset ColorSpace : inline CInt { SRGB = 0, SCRGB = 1, HDR10 = 2 }

alias GetProcAddressFn = fn void*(void* context, ZString name);
alias ContextFn = fn void(void* context);
alias SizeFn = fn void(void* context, uint* size);
alias SwapIntervalFn = fn void(void* context, PresentMode mode);
alias MakeVulkanSurfaceFn = fn ulong(void* context, uptr instance, void* get_instance_proc_addr);

<* An OpenGL context made elsewhere. *>
struct GlHooks
{
	void* context;
	GetProcAddressFn get_proc_address;
	ContextFn swap_buffers;
	SizeFn framebuffer_size;
	ContextFn make_current;
}

alias CreateVulkanInstanceFn = fn int(void* context, void* get_instance_proc_addr, void* instance_create_info, uptr* instance);
alias NameVulkanPhysicalDeviceFn = fn int(void* context, uptr instance, uptr* physical_device);
alias CreateVulkanDeviceFn = fn int(void* context, void* get_instance_proc_addr, uptr physical_device, void* device_create_info, uptr* device);

<* How an XR runtime makes a Vulkan device: the instance and the device come from the hooks, given the create infos the device would have used, on the card the hooks name. Each returns a VkResult; anything but success fails the open with NO_DEVICE. *>
struct VulkanHooks
{
	void* context;
	CreateVulkanInstanceFn create_instance;
	NameVulkanPhysicalDeviceFn physical_device;
	CreateVulkanDeviceFn create_device;
}

struct GlWindow
{
	ContextFn make_current;
	ContextFn swap_buffers;
	SizeFn framebuffer_size;
	SwapIntervalFn set_swap_interval;
}

struct WindowHooks
{
	void* context;
	MakeVulkanSurfaceFn make_vulkan_surface;
	GlWindow* gl;
}

struct SurfaceDesc
{
	uptr native_window;
	uptr native_instance;
	ulong vulkan_surface;
	WindowHooks* window;
	uint width, height;
	PresentMode present_mode;
	ColorSpace color_space;
}

constset HlslOptimization : inline CInt { FULL = 0, FAST_COMPILE = 1 }
<* Which card where there are two: the fastest, or the one that uses least power. *>
constset Adapter : inline CInt { HIGH_PERFORMANCE = 0, LOW_POWER = 1 }

alias CacheLoadFn = fn bool(void* context, char* key, void** bytes, usz* size);
alias CacheReleaseFn = fn void(void* context, void* bytes);
alias CacheStoreFn = fn void(void* context, char* key, void* bytes, usz size);
alias CacheKeepSourceFn = fn void(void* context, char* key, ZString target, char* source, usz size);

<* Compiled shaders kept between runs, keyed by a 32-byte hash. *>
struct ShaderCache
{
	void* context;
	CacheLoadFn load;
	CacheReleaseFn release;
	CacheStoreFn store;
	CacheKeepSourceFn keep_source;
}

alias TellFn = fn void(void* context, ZString sentence);

<* Told, while a call of the device's does not come back, that the card has got
   nothing done for ten seconds and after a minute that the device was given
   up: on the thread that waits, which may not use the device from there.
   Something done is a named part, a pass or a submit begun or ended on
   Direct3D 12, and all that was handed over at once on Vulkan. *>
struct Teller
{
	void* context;
	TellFn tell;
}

struct DeviceDesc
{
	Backend backend;
	GlHooks* gl;
	bool debug;
	bool software;
	ShaderCache* shader_cache;
	HlslOptimization hlsl_optimization;
	Adapter adapter;
	<* The card by its LUID (LowPart in the low 32 bits), as an XR runtime names it; it wins over adapter. Zero: by adapter. *>
	ulong adapter_luid;
	<* Vulkan's instance and device made by the caller; with it, the device picks no card itself, though adapter_luid with software is still refused. May be null. *>
	VulkanHooks* vulkan;
	<* Copied; may be null. *>
	Teller* teller;
	<* Only shaders and pipelines are made on it, and nothing else is asked of it: on Direct3D 12 it opens in a moment. *>
	bool compiles_only;
}

// --- What a device can do -----------------------------------------------------

constset FormatFlag : inline char { SAMPLED = 1, FILTERABLE = 2, RENDER_TARGET = 4, BLENDABLE = 8, GENERATE_MIPS = 16, STORAGE = 32 }

struct FormatSupport
{
	char flags;
	char sample_counts;
	char dimensions;
	char reserved;
}

struct Limits
{
	uint max_texture_2d, max_texture_3d, max_texture_cube, max_texture_layers;
	uint max_anisotropy, max_color_attachments, uniform_offset_alignment;
	uint storage_offset_alignment;
	<* Slots, in compute and, with GRAPHICS_STORAGE, drawing. *>
	uint max_storage_buffers, max_storage_textures;
	<* Workgroups along each axis of a dispatch or mesh draw. *>
	uint max_dispatch;
	uint max_bindless_textures, max_bindless_samplers;
	<* The side, in pixels, of what one texel of a shading rate picture covers; 0 without SHADING_RATE. *>
	uint shading_rate_tile;
	<* Bit 1 << ShadingRate for each rate the device has. *>
	uint shading_rates;
}

constset Feature : inline uint
{
	SAMPLER_BORDER = 1,
	SAMPLER_LOD_BIAS = 2,
	COMPRESSED_PARTIAL_BLOCKS = 4,
	RENDER_TARGET_ORIGIN_BOTTOM_LEFT = 8,
	TIMESTAMPS = 16,
	COMPUTE = 32,
	GRAPHICS_STORAGE = 64,
	INDIRECT = 128,
	INDIRECT_COUNT = 256,
	MESH_SHADERS = 512,
	BINDLESS = 1024,
	ASYNC_COMPUTE = 2048,
	PIPELINE_CACHE = 4096,
	HDR = 8192,
	<* Device.cmd_upscale: Direct3D 12 and Vulkan on Windows, with AMD's library beside this one. *>
	UPSCALE = 16384,
	<* Ray meshes and scenes built, refitted and compacted, on Direct3D 12 and Vulkan... *>
	RAY_STRUCTURES = 32768,
	<* ...and traced from compute and fragment shaders, on Direct3D 12, as t0 of space 2 in HLSL. *>
	RAY_QUERIES = 65536,
	<* PassDesc.shading_rate: Direct3D 12 with variable shading rate tier 2. *>
	SHADING_RATE = 131072,
	<* Pictures and fences another program shares are opened, on Direct3D 11.4, 12 and Vulkan on Windows... *>
	OPENS_SHARED = 262144,
	<* ...and made, on Direct3D 12. *>
	MAKES_SHARED = 524288,
}

struct Caps
{
	Limits limits;
	uint features;
	FormatSupport[Format.COUNT] formats;
}

struct Memory { ulong total_kib, available_kib, evictions, evicted_kib; }

<* Nanoseconds from the first mark of a finished frame; bit n of kept: mark n was reached. frames_since: how many frames with marks came after it until it was asked for. *>
struct Timings
{
	ulong[MAX_TIMESTAMPS] marks;
	uint kept;
	uint frames_since;
}

struct Info
{
	Backend backend;
	ZString renderer;
	ZString name;
}

// --- The device ---------------------------------------------------------------

extern fn uint abi_version() @cname("fx_rhi_abi_version");
extern fn Backend* fx_rhi_available(usz* count);
extern fn bool vulkan_loader_available() @cname("fx_rhi_vulkan_loader_available");
extern fn Result fx_rhi_hlsl_precompile(ShaderCache* cache, HlslOptimization optimization, ZString target, ZString source);
extern fn Result fx_rhi_device_open(DeviceDesc* desc, Device* out);

<* The backends this build can open, NONE among them. *>
fn Backend[] available()
{
	usz count;
	Backend* all = fx_rhi_available(&count);
	return all[:count];
}

<* An HLSL stage compiled into the cache ahead of the device that makes it, from any thread: see fx_rhi_hlsl_precompile. *>
fn void? hlsl_precompile(ShaderCache* cache, ZString target, ZString source, HlslOptimization optimization = HlslOptimization.FULL)
	=> check(fx_rhi_hlsl_precompile(cache, optimization, target, source));

fn Device? open(DeviceDesc* desc)
{
	Device device;
	check(fx_rhi_device_open(desc, &device))!;
	return device;
}

<* Destroys everything still alive on it, then the device. *>
extern fn void Device.close(self) @cname("fx_rhi_device_close");
extern fn Backend Device.backend(self) @cname("fx_rhi_device_backend");
extern fn Info Device.info(self) @cname("fx_rhi_device_info");
extern fn Clip Device.clip(self) @cname("fx_rhi_device_clip");
extern fn Caps* Device.caps(self) @cname("fx_rhi_device_caps");
extern fn bool Device.memory(self, Memory* out) @cname("fx_rhi_device_memory");
<* The marks of the newest finished frame, never waiting; false if none. *>
extern fn bool Device.timings(self, Timings* out) @cname("fx_rhi_device_timings");
<* The last shader log or refusal, "" when nothing went wrong. *>
extern fn ZString Device.diagnostics(self) @cname("fx_rhi_device_diagnostics");
extern fn bool Device.vulkan_instance(self, uptr* instance, void** get_instance_proc_addr) @cname("fx_rhi_vulkan_instance");

<* What a device is made of, for a library that shares it: borrowed, good until the device closes. *>
struct NativeDevice
{
	uptr device;          // ID3D11Device*, ID3D12Device*, VkDevice
	uptr queue;           // ID3D12CommandQueue*, VkQueue; 0 on Direct3D 11
	uptr instance;        // VkInstance; 0 on Direct3D
	uptr physical_device; // VkPhysicalDevice; 0 on Direct3D
	uint queue_family;
	uint queue_index;
	ulong adapter_luid;   // zero where the API has none
}

<* The device's own handles; false on NONE, GL, GLES and WebGL, which have none. *>
extern fn bool Device.native(self, NativeDevice* out) @cname("fx_rhi_device_native");
<* A DXGI_FORMAT (the typed one) or a VkFormat; 0 where there is none. *>
extern fn long Device.native_format(self, Format format) @cname("fx_rhi_native_format");
<* The texture's own image: an ID3D11Texture2D* or 3D, an ID3D12Resource* or a VkImage; 0 where there is none. *>
extern fn uptr Device.texture_native(self, Texture texture) @cname("fx_rhi_texture_native");

<* What an image made outside the device is in between the device's submits: the state it arrives in, and the state every submit that touched it leaves it in. One not SAMPLED is drawn into and copied, never sampled. *>
constset OutsideState : inline CInt { RENDER_TARGET = 0, DEPTH_WRITE = 1, SAMPLED = 2 }

struct OutsideTextureDesc
{
	uptr image;          // ID3D11Texture2D*, ID3D12Resource*, VkImage, made on this device
	TextureDesc texture; // D2 or D2_ARRAY, one level, no data; usage no more than the image was made with, 0 for the state's
	OutsideState state;
}

extern fn Result fx_rhi_wrap_texture(Device device, OutsideTextureDesc* desc, Texture* out);

<* A texture over an image made outside the device, such as an XR runtime's swapchain image, used as the device's own, sampled only when handed back SAMPLED, and handed back after every submit; destroying it leaves the image, which its owner may destroy as soon as that returns. *>
fn Texture? Device.wrap_texture(self, OutsideTextureDesc* desc)
{
	Texture out;
	check(fx_rhi_wrap_texture(self, desc, &out))!;
	return out;
}

// --- Shared with another program ----------------------------------------------

extern fn Result fx_rhi_create_shared_texture(Device device, TextureDesc* desc, Texture* out, uptr* handle);
extern fn Result fx_rhi_open_shared_texture(Device device, uptr handle, TextureDesc* desc, Texture* out);
extern fn Result fx_rhi_create_shared_fence(Device device, SharedFence* out, uptr* handle);
extern fn Result fx_rhi_open_shared_fence(Device device, uptr handle, SharedFence* out);
extern fn void Device.destroy_shared_fence(self, SharedFence fence) @cname("fx_rhi_destroy_shared_fence");
extern fn Result fx_rhi_signal_shared_fence(Device device, SharedFence fence, ulong value);
<* What the fence has reached, never waiting; ulong.max once either program's device has stopped, whose work is then not done. *>
extern fn ulong Device.shared_fence_value(self, SharedFence fence) @cname("fx_rhi_shared_fence_value");

<* A picture another program on the same card opens, nothing copied: D2, one level, no data. The handle is Windows', good in this program until DuplicateHandle gives it to the other; the caller closes it. *>
fn Texture? Device.create_shared_texture(self, TextureDesc* desc, uptr* handle)
{
	Texture out;
	check(fx_rhi_create_shared_texture(self, desc, &out, handle))!;
	return out;
}

<* A picture another program made so; both say the same width, height and format. *>
fn Texture? Device.open_shared_texture(self, uptr handle, TextureDesc* desc)
{
	Texture out;
	check(fx_rhi_open_shared_texture(self, handle, desc, &out))!;
	return out;
}

<* A number that grows from zero; handle null: one for this device alone. *>
fn SharedFence? Device.create_shared_fence(self, uptr* handle = null)
{
	SharedFence out;
	check(fx_rhi_create_shared_fence(self, &out, handle))!;
	return out;
}

fn SharedFence? Device.open_shared_fence(self, uptr handle)
{
	SharedFence out;
	check(fx_rhi_open_shared_fence(self, handle, &out))!;
	return out;
}

<* The fence reaches value, larger than the last, once the card has done all submitted so far. *>
fn void? Device.signal_shared_fence(self, SharedFence fence, ulong value) => check(fx_rhi_signal_shared_fence(self, fence, value));

// --- Resources ----------------------------------------------------------------

extern fn Result fx_rhi_create_buffer(Device device, BufferDesc* desc, Buffer* out);
extern fn void Device.destroy_buffer(self, Buffer buffer) @cname("fx_rhi_destroy_buffer");
extern fn Result fx_rhi_update_buffer(Device device, Buffer buffer, usz offset, void* bytes, usz size);
extern fn Result fx_rhi_read_buffer(Device device, Buffer buffer, usz offset, void* out, usz size);
extern fn Result fx_rhi_read_buffer_later(Device device, Buffer buffer, usz offset, usz size, Readback* out);
extern fn bool fx_rhi_take_readback(Device device, Readback readback, void* out);
<* A readback not wanted any more. *>
extern fn void Device.drop_readback(self, Readback readback) @cname("fx_rhi_drop_readback");
extern fn Result fx_rhi_create_texture(Device device, TextureDesc* desc, Texture* out);
extern fn void Device.destroy_texture(self, Texture texture) @cname("fx_rhi_destroy_texture");
extern fn Result fx_rhi_write_texture(Device device, Texture texture, TextureRegion* region, void* bytes, usz size, usz row_pitch, usz slice_pitch);
extern fn Result fx_rhi_read_texture(Device device, Texture texture, Subresource* sub, void* out, usz capacity);
extern fn Result fx_rhi_texture_info_of(Device device, Texture texture, TextureInfo* out);
extern fn Result fx_rhi_create_sampler(Device device, SamplerDesc* desc, Sampler* out);
extern fn void Device.destroy_sampler(self, Sampler sampler) @cname("fx_rhi_destroy_sampler");
extern fn Result fx_rhi_create_shader(Device device, ShaderDesc* desc, Shader* out);
extern fn void Device.destroy_shader(self, Shader shader) @cname("fx_rhi_destroy_shader");
extern fn Result fx_rhi_create_pipeline(Device device, PipelineDesc* desc, Pipeline* out);
extern fn Result fx_rhi_create_compute_pipeline(Device device, ComputePipelineDesc* desc, Pipeline* out);
extern fn void Device.destroy_pipeline(self, Pipeline pipeline) @cname("fx_rhi_destroy_pipeline");
extern fn Result fx_rhi_create_bindless(Device device, BindlessDesc* desc, Bindless* out);
extern fn void Device.destroy_bindless(self, Bindless table) @cname("fx_rhi_destroy_bindless");
extern fn Result fx_rhi_bindless_texture(Device device, Bindless table, uint index, Texture texture);
extern fn Result fx_rhi_bindless_sampler(Device device, Bindless table, uint index, Sampler sampler);
extern fn Result fx_rhi_create_ray_mesh(Device device, RayMeshDesc* desc, RayMesh* out);
extern fn void Device.destroy_ray_mesh(self, RayMesh mesh) @cname("fx_rhi_destroy_ray_mesh");
extern fn Result fx_rhi_create_ray_scene(Device device, RaySceneDesc* desc, RayScene* out);
extern fn void Device.destroy_ray_scene(self, RayScene scene) @cname("fx_rhi_destroy_ray_scene");
extern fn Result fx_rhi_ray_mesh_info_of(Device device, RayMesh mesh, RayInfo* out);
extern fn Result fx_rhi_ray_scene_info_of(Device device, RayScene scene, RayInfo* out);
extern fn Result fx_rhi_create_surface(Device device, SurfaceDesc* desc, Surface* out);
extern fn void Device.destroy_surface(self, Surface surface) @cname("fx_rhi_destroy_surface");
extern fn Result fx_rhi_resize_surface(Device device, Surface surface, uint width, uint height);
extern fn Result fx_rhi_surface_size(Device device, Surface surface, uint* width, uint* height);
extern fn Result fx_rhi_set_present_mode(Device device, Surface surface, PresentMode mode);
extern fn Result fx_rhi_present(Device device, Surface surface);
<* A bit (1 << ColorSpace) per colour space the surface's display takes now; SRGB always. *>
extern fn uint Device.surface_color_spaces(self, Surface surface) @cname("fx_rhi_surface_color_spaces");
extern fn Result fx_rhi_set_color_space(Device device, Surface surface, ColorSpace space);
<* The format a pass draws into the surface in, for its pipelines. *>
extern fn Format Device.surface_format(self, Surface surface) @cname("fx_rhi_surface_format");

fn Buffer? Device.create_buffer(self, BufferDesc* desc)
{
	Buffer out;
	check(fx_rhi_create_buffer(self, desc, &out))!;
	return out;
}
fn void? Device.update_buffer(self, Buffer buffer, usz offset, char[] bytes) => check(fx_rhi_update_buffer(self, buffer, offset, bytes.ptr, bytes.len));
<* What the GPU left in a buffer, once everything submitted is done. *>
fn void? Device.read_buffer(self, Buffer buffer, usz offset, char[] out) => check(fx_rhi_read_buffer(self, buffer, offset, out.ptr, out.len));
<* The same bytes without waiting for them: copied behind everything submitted so far, to take once the GPU is past it. *>
fn Readback? Device.read_buffer_later(self, Buffer buffer, usz offset, usz size)
{
	Readback out;
	check(fx_rhi_read_buffer_later(self, buffer, offset, size, &out))!;
	return out;
}
<* Never waits: false until the copy is made, then true with the bytes in out, which holds as many as were asked, and the readback gone. *>
fn bool Device.take_readback(self, Readback readback, char[] out) => fx_rhi_take_readback(self, readback, out.ptr);

fn Texture? Device.create_texture(self, TextureDesc* desc)
{
	Texture out;
	check(fx_rhi_create_texture(self, desc, &out))!;
	return out;
}
<* A box of one level (region null: all of level zero, every layer); rows top first, zero pitch tight. *>
fn void? Device.write_texture(self, Texture texture, TextureRegion* region, char[] bytes, usz row_pitch = 0, usz slice_pitch = 0)
	=> check(fx_rhi_write_texture(self, texture, region, bytes.ptr, bytes.len, row_pitch, slice_pitch));
<* One image (sub null: level zero, layer zero) as RGBA8, top row first, tight. *>
fn void? Device.read_texture(self, Texture texture, Subresource* sub, char[] out)
	=> check(fx_rhi_read_texture(self, texture, sub, out.ptr, out.len));
fn TextureInfo? Device.texture_info(self, Texture texture)
{
	TextureInfo out;
	check(fx_rhi_texture_info_of(self, texture, &out))!;
	return out;
}

fn Sampler? Device.create_sampler(self, SamplerDesc* desc)
{
	Sampler out;
	check(fx_rhi_create_sampler(self, desc, &out))!;
	return out;
}
<* Compiles and links; on failure the driver's log is the diagnostics. *>
fn Shader? Device.create_shader(self, ShaderDesc* desc)
{
	Shader out;
	check(fx_rhi_create_shader(self, desc, &out))!;
	return out;
}
fn Pipeline? Device.create_pipeline(self, PipelineDesc* desc)
{
	Pipeline out;
	check(fx_rhi_create_pipeline(self, desc, &out))!;
	return out;
}
fn Pipeline? Device.create_compute_pipeline(self, ComputePipelineDesc* desc)
{
	Pipeline out;
	check(fx_rhi_create_compute_pipeline(self, desc, &out))!;
	return out;
}

<* Every index reads nothing until it is put. *>
fn Bindless? Device.create_bindless(self, BindlessDesc* desc)
{
	Bindless out;
	check(fx_rhi_create_bindless(self, desc, &out))!;
	return out;
}
<* A sampled texture (or none) at an index, outside any frame in flight that reads it. *>
fn void? Device.bindless_texture(self, Bindless table, uint index, Texture texture) => check(fx_rhi_bindless_texture(self, table, index, texture));
fn void? Device.bindless_sampler(self, Bindless table, uint index, Sampler sampler) => check(fx_rhi_bindless_sampler(self, table, index, sampler));

<* It holds nothing until a list builds it. A mesh destroyed must be in no scene traced after. *>
fn RayMesh? Device.create_ray_mesh(self, RayMeshDesc* desc)
{
	RayMesh out;
	check(fx_rhi_create_ray_mesh(self, desc, &out))!;
	return out;
}
fn RayScene? Device.create_ray_scene(self, RaySceneDesc* desc)
{
	RayScene out;
	check(fx_rhi_create_ray_scene(self, desc, &out))!;
	return out;
}
<* Where it is and its size, never waiting. *>
fn RayInfo? Device.ray_mesh_info(self, RayMesh mesh)
{
	RayInfo out;
	check(fx_rhi_ray_mesh_info_of(self, mesh, &out))!;
	return out;
}
fn RayInfo? Device.ray_scene_info(self, RayScene scene)
{
	RayInfo out;
	check(fx_rhi_ray_scene_info_of(self, scene, &out))!;
	return out;
}

fn Surface? Device.create_surface(self, SurfaceDesc* desc)
{
	Surface out;
	check(fx_rhi_create_surface(self, desc, &out))!;
	return out;
}
<* The window changed size; nothing may be drawing. Zero (minimised) is ignored. *>
fn void? Device.resize_surface(self, Surface surface, uint width, uint height) => check(fx_rhi_resize_surface(self, surface, width, height));
fn uint[2]? Device.surface_size(self, Surface surface)
{
	uint[2] size;
	check(fx_rhi_surface_size(self, surface, &size[0], &size[1]))!;
	return size;
}
fn void? Device.set_present_mode(self, Surface surface, PresentMode mode) => check(fx_rhi_set_present_mode(self, surface, mode));
fn void? Device.present(self, Surface surface) => check(fx_rhi_present(self, surface));
<* Remakes the surface's buffers in that colour space; nothing may be drawing. UNSUPPORTED leaves it in SRGB. *>
fn void? Device.set_color_space(self, Surface surface, ColorSpace space) => check(fx_rhi_set_color_space(self, surface, space));

// --- Recording ----------------------------------------------------------------

constset CommandKind : inline uint
{
	BEGIN_PASS = 0, END_PASS, SET_PIPELINE, SET_VIEWPORT, SET_SCISSOR, SET_VERTEX_BUFFER, SET_INDEX_BUFFER,
	SET_UNIFORM_BUFFER, SET_TEXTURE, DRAW, DRAW_INDEXED, GENERATE_MIPS, TIMESTAMP,
	SET_STORAGE_BUFFER, SET_STORAGE_TEXTURE, SET_BINDLESS, DISPATCH, DISPATCH_INDIRECT, DRAW_INDIRECT, DRAW_INDEXED_INDIRECT,
	DRAW_MESH, DRAW_MESH_INDIRECT, BARRIER, UPSCALE,
	BUILD_RAY_MESH, COMPACT_RAY_MESH, BUILD_RAY_SCENE, SET_RAY_SCENE, NAME,
}

<* From nothing, or refitted: the triangles it was built with moved to where their vertices are now. *>
constset RayBuild : inline CInt { BUILD = 0, REFIT = 1 }

<* What a resource shaders write is open to: READ by draws, dispatches, copies
   and indirect arguments, or STORAGE, bound for shaders to write. Every such
   resource starts in READ. *>
constset Access : inline uint { READ = 0, STORAGE = 1 }
<* What a barrier's handle is: a buffer, a texture, or nothing (every storage write so far). *>
constset BarrierOf : inline uint { BUFFER = 0, TEXTURE = 1, ALL = 2 }
<* Where a list goes: the queue that draws, or one that dispatches beside it. *>
constset Queue : inline CInt { GRAPHICS = 0, COMPUTE = 1 }

// The arguments an indirect command reads from its buffer, each four bytes.
struct DrawArguments { uint vertex_count, instance_count, first_vertex, first_instance; }
struct DrawIndexedArguments { uint index_count, instance_count, first_index; int base_vertex; uint first_instance; }
struct DispatchArguments { uint x, y, z; }

<* One command, 48 bytes. slot: the vertex, uniform, texture or storage slot,
   an index buffer's format, a timestamp's mark, a scissor's 1 (rect) or 0
   (none), a barrier's BarrierOf, a ray mesh's RayBuild, a name's bytes, which
   are from handle on. A recorded begin_pass keeps a copy of *pass,
   and an upscale of *upscale.
   Outside a pass, pipelines and bindings are a dispatch's; inside, a draw's.
   A storage slot nothing was bound to reads zeros and writes nowhere, and a
   uniform slot reads zeros; a ray scene a shader reads has to be bound, or a
   card may stop. *>
struct Command
{
	CommandKind kind;
	uint slot;
	ulong handle;
	ulong sampler;
	union
	{
		struct range { uint offset, size; }
		struct draw { uint count, instances, first; int base_vertex; }
		struct groups { uint x, y, z; }
		<* draw_count commands stride bytes apart from offset; with a count buffer, as many as its uint at count_offset says. *>
		struct indirect { uint offset, draw_count, stride, count_offset; ulong count_buffer; }
		struct level { uint mip; }
		struct barrier { uint after, before; }
		<* The buffer of the vertices is in sampler, as a ray scene's instances are. *>
		struct ray_mesh { uint vertex_offset, index_offset; ulong index_buffer; }
		struct ray_instances { uint offset, count; }
		Viewport viewport;
		Rect scissor;
		PassDesc* pass;
		UpscaleDesc* upscale;
		ulong[3] reserved;
	}
}

fn Command begin_pass(PassDesc* pass) => { .kind = CommandKind.BEGIN_PASS, .pass = pass };
fn Command end_pass() => { .kind = CommandKind.END_PASS };
fn Command set_pipeline(Pipeline pipeline) => { .kind = CommandKind.SET_PIPELINE, .handle = (ulong)pipeline };
fn Command set_viewport(Viewport viewport) => { .kind = CommandKind.SET_VIEWPORT, .viewport = viewport };
fn Command set_scissor(Rect rect) => { .kind = CommandKind.SET_SCISSOR, .slot = 1, .scissor = rect };
fn Command no_scissor() => { .kind = CommandKind.SET_SCISSOR };
fn Command set_vertex_buffer(uint slot, Buffer buffer, uint offset = 0)
	=> { .kind = CommandKind.SET_VERTEX_BUFFER, .slot = slot, .handle = (ulong)buffer, .range = { offset, 0 } };
fn Command set_index_buffer(Buffer buffer, IndexFormat format = IndexFormat.U16)
	=> { .kind = CommandKind.SET_INDEX_BUFFER, .slot = (uint)format, .handle = (ulong)buffer };
<* offset = size = 0: the whole buffer. *>
fn Command set_uniform_buffer(uint slot, Buffer buffer, uint offset = 0, uint size = 0)
	=> { .kind = CommandKind.SET_UNIFORM_BUFFER, .slot = slot, .handle = (ulong)buffer, .range = { offset, size } };
fn Command set_texture(uint slot, Texture texture, Sampler sampler)
	=> { .kind = CommandKind.SET_TEXTURE, .slot = slot, .handle = (ulong)texture, .sampler = (ulong)sampler };
fn Command draw(uint count, uint instances = 1, uint first = 0)
	=> { .kind = CommandKind.DRAW, .draw = { count, instances, first, 0 } };
fn Command draw_indexed(uint count, uint instances = 1, uint first = 0, int base_vertex = 0)
	=> { .kind = CommandKind.DRAW_INDEXED, .draw = { count, instances, first, base_vertex } };
fn Command generate_mips(Texture texture) => { .kind = CommandKind.GENERATE_MIPS, .handle = (ulong)texture };
fn Command timestamp(uint mark) => { .kind = CommandKind.TIMESTAMP, .slot = mark };
<* What the commands after it are for, up to the next name or the end of the list: told should the card stop. Cut to MAX_NAME bytes. *>
fn Command name(String text)
{
	usz size = text.len;
	if (size > MAX_NAME) for (size = MAX_NAME; size > 0 && (text[size] & 0xC0) == 0x80;) size--; // not in the middle of a letter
	Command c = { .kind = CommandKind.NAME, .slot = (uint)size };
	((char*)&c.handle)[:size] = text[:size];
	return c;
}
<* offset = size = 0: the whole buffer. *>
fn Command set_storage_buffer(uint slot, Buffer buffer, uint offset = 0, uint size = 0)
	=> { .kind = CommandKind.SET_STORAGE_BUFFER, .slot = slot, .handle = (ulong)buffer, .range = { offset, size } };
fn Command set_storage_texture(uint slot, Texture texture, uint mip = 0)
	=> { .kind = CommandKind.SET_STORAGE_TEXTURE, .slot = slot, .handle = (ulong)texture, .level = { mip } };
fn Command set_bindless(Bindless table) => { .kind = CommandKind.SET_BINDLESS, .handle = (ulong)table };
fn Command dispatch(uint x, uint y = 1, uint z = 1) => { .kind = CommandKind.DISPATCH, .groups = { x, y, z } };
fn Command draw_mesh(uint x, uint y = 1, uint z = 1) => { .kind = CommandKind.DRAW_MESH, .groups = { x, y, z } };
<* The DispatchArguments at offset. *>
fn Command dispatch_indirect(Buffer buffer, uint offset = 0)
	=> { .kind = CommandKind.DISPATCH_INDIRECT, .handle = (ulong)buffer, .indirect = { offset, 1, 0, 0, 0 } };
<* draw_count DrawArguments stride bytes apart (zero: packed); with a count buffer, as many as it says, up to draw_count. *>
fn Command draw_indirect(Buffer buffer, uint offset = 0, uint draw_count = 1, uint stride = 0, Buffer count_buffer = (Buffer)0, uint count_offset = 0)
	=> { .kind = CommandKind.DRAW_INDIRECT, .handle = (ulong)buffer, .indirect = { offset, draw_count, stride, count_offset, (ulong)count_buffer } };
fn Command draw_indexed_indirect(Buffer buffer, uint offset = 0, uint draw_count = 1, uint stride = 0, Buffer count_buffer = (Buffer)0, uint count_offset = 0)
	=> { .kind = CommandKind.DRAW_INDEXED_INDIRECT, .handle = (ulong)buffer, .indirect = { offset, draw_count, stride, count_offset, (ulong)count_buffer } };
fn Command draw_mesh_indirect(Buffer buffer, uint offset = 0, uint draw_count = 1, uint stride = 0, Buffer count_buffer = (Buffer)0, uint count_offset = 0)
	=> { .kind = CommandKind.DRAW_MESH_INDIRECT, .handle = (ulong)buffer, .indirect = { offset, draw_count, stride, count_offset, (ulong)count_buffer } };
<* Outside a pass: what wrote the buffer is seen by what reads (READ) or writes (STORAGE) it after. *>
fn Command barrier_buffer(Buffer buffer, Access after)
	=> { .kind = CommandKind.BARRIER, .slot = BarrierOf.BUFFER, .handle = (ulong)buffer, .barrier = { after, after } };
fn Command barrier_texture(Texture texture, Access after)
	=> { .kind = CommandKind.BARRIER, .slot = BarrierOf.TEXTURE, .handle = (ulong)texture, .barrier = { after, after } };
<* Every storage write so far, before every read and write after. *>
fn Command barrier_all() => { .kind = CommandKind.BARRIER, .slot = BarrierOf.ALL, .barrier = { Access.STORAGE, Access.STORAGE } };
<* Outside a pass, on the graphics queue, where the caps have UPSCALE. *>
fn Command upscale(UpscaleDesc* desc) => { .kind = CommandKind.UPSCALE, .upscale = desc };
<* Outside a pass, on the graphics queue, where the caps have RAY_STRUCTURES: from buffers made with RAYS, in READ. *>
fn Command build_ray_mesh(RayMesh mesh, Buffer vertices, Buffer indices, RayBuild how = RayBuild.BUILD, uint vertex_offset = 0, uint index_offset = 0)
	=> { .kind = CommandKind.BUILD_RAY_MESH, .slot = (uint)how, .handle = (ulong)mesh, .sampler = (ulong)vertices,
	     .ray_mesh = { vertex_offset, index_offset, (ulong)indices } };
<* Into the memory it needs, once ray_mesh_info has compacted_bytes: its address is then another. *>
fn Command compact_ray_mesh(RayMesh mesh) => { .kind = CommandKind.COMPACT_RAY_MESH, .handle = (ulong)mesh };
<* count RayInstances from offset, a multiple of 16; built again after any mesh in it is. *>
fn Command build_ray_scene(RayScene scene, Buffer instances, uint count, uint offset = 0)
	=> { .kind = CommandKind.BUILD_RAY_SCENE, .handle = (ulong)scene, .sampler = (ulong)instances, .ray_instances = { offset, count } };
<* The scene shaders trace, where the caps have RAY_QUERIES. *>
fn Command set_ray_scene(RayScene scene) => { .kind = CommandKind.SET_RAY_SCENE, .handle = (ulong)scene };

<* Start a frame's list, emptying the last. *>
extern fn void Device.begin(self) @cname("fx_rhi_begin");
extern fn void fx_rhi_record(Device device, Command* commands, usz count);
extern fn Result fx_rhi_submit(Device device);

<* Many commands in one call: how a frame is best recorded. *>
fn void Device.record(self, Command[] commands) => fx_rhi_record(self, commands.ptr, commands.len);
<* Check the list, hand it to the backend and empty it, refused or not. *>
fn void? Device.submit(self) => check(fx_rhi_submit(self));

extern fn Result fx_rhi_submit_to(Device device, Queue queue, Fence wait, Fence* done);
<* The list to a queue, after the GPU reaches wait (zero: at once); the fence of its end. *>
fn Fence? Device.submit_to(self, Queue queue, Fence wait = (Fence)0)
{
	Fence done;
	check(fx_rhi_submit_to(self, queue, wait, &done))!;
	return done;
}
<* Whether the GPU is past a fence, never waiting. *>
extern fn bool Device.fence_reached(self, Fence fence) @cname("fx_rhi_fence_reached");
extern fn Result fx_rhi_wait_fence(Device device, Fence fence);
fn void? Device.wait_fence(self, Fence fence) => check(fx_rhi_wait_fence(self, fence));
<* Everything submitted so far, on every queue: for what a list named, taken after that list's submit. Asking whether the GPU is past it never waits and hands nothing over. *>
extern fn Point Device.point_now(self) @cname("fx_rhi_point_now");
extern fn bool Device.point_passed(self, Point point) @cname("fx_rhi_point_passed");
extern fn Result fx_rhi_flush(Device device);
<* Hands everything submitted so far to the GPU's queue now, without waiting and without a surface: what an XR runtime needs before a swapchain image goes back to it. *>
fn void? Device.flush(self) => check(fx_rhi_flush(self));

extern fn void Device.cmd_begin_pass(self, PassDesc* pass) @cname("fx_rhi_cmd_begin_pass");
extern fn void Device.cmd_end_pass(self) @cname("fx_rhi_cmd_end_pass");
extern fn void Device.cmd_set_pipeline(self, Pipeline pipeline) @cname("fx_rhi_cmd_set_pipeline");
extern fn void Device.cmd_set_viewport(self, Viewport viewport) @cname("fx_rhi_cmd_set_viewport");
<* null: no scissor. *>
extern fn void Device.cmd_set_scissor(self, Rect* rect) @cname("fx_rhi_cmd_set_scissor");
extern fn void Device.cmd_set_vertex_buffer(self, uint slot, Buffer buffer, uint offset) @cname("fx_rhi_cmd_set_vertex_buffer");
extern fn void Device.cmd_set_index_buffer(self, Buffer buffer, IndexFormat format) @cname("fx_rhi_cmd_set_index_buffer");
extern fn void Device.cmd_set_uniform_buffer(self, uint slot, Buffer buffer, uint offset, uint size) @cname("fx_rhi_cmd_set_uniform_buffer");
extern fn void Device.cmd_set_texture(self, uint slot, Texture texture, Sampler sampler) @cname("fx_rhi_cmd_set_texture");
extern fn void Device.cmd_draw(self, uint vertex_count, uint instance_count, uint first_vertex) @cname("fx_rhi_cmd_draw");
extern fn void Device.cmd_draw_indexed(self, uint index_count, uint instance_count, uint first_index, int base_vertex) @cname("fx_rhi_cmd_draw_indexed");
extern fn void Device.cmd_generate_mips(self, Texture texture) @cname("fx_rhi_cmd_generate_mips");
extern fn void Device.cmd_timestamp(self, uint mark) @cname("fx_rhi_cmd_timestamp");
extern fn void Device.cmd_name(self, ZString name) @cname("fx_rhi_cmd_name");
extern fn void Device.cmd_set_storage_buffer(self, uint slot, Buffer buffer, uint offset, uint size) @cname("fx_rhi_cmd_set_storage_buffer");
extern fn void Device.cmd_set_storage_texture(self, uint slot, Texture texture, uint mip) @cname("fx_rhi_cmd_set_storage_texture");
extern fn void Device.cmd_set_bindless(self, Bindless table) @cname("fx_rhi_cmd_set_bindless");
extern fn void Device.cmd_dispatch(self, uint x, uint y, uint z) @cname("fx_rhi_cmd_dispatch");
extern fn void Device.cmd_dispatch_indirect(self, Buffer buffer, uint offset) @cname("fx_rhi_cmd_dispatch_indirect");
extern fn void Device.cmd_draw_indirect(self, Buffer buffer, uint offset, uint draw_count, uint stride, Buffer count_buffer, uint count_offset) @cname("fx_rhi_cmd_draw_indirect");
extern fn void Device.cmd_draw_indexed_indirect(self, Buffer buffer, uint offset, uint draw_count, uint stride, Buffer count_buffer, uint count_offset) @cname("fx_rhi_cmd_draw_indexed_indirect");
extern fn void Device.cmd_draw_mesh(self, uint x, uint y, uint z) @cname("fx_rhi_cmd_draw_mesh");
extern fn void Device.cmd_draw_mesh_indirect(self, Buffer buffer, uint offset, uint draw_count, uint stride, Buffer count_buffer, uint count_offset) @cname("fx_rhi_cmd_draw_mesh_indirect");
extern fn void Device.cmd_barrier_buffer(self, Buffer buffer, Access after) @cname("fx_rhi_cmd_barrier_buffer");
extern fn void Device.cmd_barrier_texture(self, Texture texture, Access after) @cname("fx_rhi_cmd_barrier_texture");
extern fn void Device.cmd_barrier_all(self) @cname("fx_rhi_cmd_barrier_all");
extern fn void Device.cmd_build_ray_mesh(self, RayMesh mesh, Buffer vertices, uint vertex_offset, Buffer indices, uint index_offset, RayBuild how) @cname("fx_rhi_cmd_build_ray_mesh");
extern fn void Device.cmd_compact_ray_mesh(self, RayMesh mesh) @cname("fx_rhi_cmd_compact_ray_mesh");
extern fn void Device.cmd_build_ray_scene(self, RayScene scene, Buffer instances, uint offset, uint count) @cname("fx_rhi_cmd_build_ray_scene");
extern fn void Device.cmd_set_ray_scene(self, RayScene scene) @cname("fx_rhi_cmd_set_ray_scene");

<* A frame drawn smaller made into a larger one from it and the frames before, by AMD FidelityFX Super Resolution
   3.1. Colour, depth and motion are sampled textures in READ, as large as the drawn frame or larger; the output is
   a storage texture in STORAGE. Motion's first two channels times motion_scale are, in the drawn frame's pixels,
   the way from where a pixel is to where it was a frame before; the jitter is the projection's offset this frame,
   in the drawn frame's pixels; both run x to the right and y down. *>
constset UpscaleFlags : inline uint
{
	HDR = 1,            // colour is linear light past one
	DEPTH_REVERSED = 2, // the near plane's depth is one
	DEPTH_INFINITE = 4, // and there is no far plane
	RESET = 8,          // the frames before are dropped: a cut
}

struct UpscaleDesc
{
	Texture color, depth, motion, output;
	uint render_width, render_height;
	float jitter_x, jitter_y;
	float motion_scale_x, motion_scale_y;
	float sharpness; // 0 (none) to 1
	float frame_seconds;
	float near_plane, far_plane, vertical_fov; // metres, and radians
	UpscaleFlags flags;
}

extern fn void Device.cmd_upscale(self, UpscaleDesc* desc) @cname("fx_rhi_cmd_upscale");

// SPDX-License-Identifier: BSL-1.0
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

const uint ABI_VERSION = 1;
const usz MAX_COLOR_ATTACHMENTS = 8;
const usz MAX_VERTEX_BUFFERS = 32;
const usz MAX_TEXTURE_SLOTS = 16;
const usz MAX_TIMESTAMPS = 32;
const uint MAX_UNIFORM_RANGE = 65536;
const uint FULL_MIPS = 0xFFFF_FFFF;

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

constset BufferKind : inline CInt { VERTEX = 0, INDEX = 1, UNIFORM = 2 }

struct BufferDesc
{
	BufferKind kind;
	bool dynamic;
	usz size;
	void* data;
	usz data_size;
	ZString label;
}

constset Dimension : inline CInt { D2 = 0, CUBE = 1, D3 = 2, D2_ARRAY = 3 }
<* Zero is SAMPLED. *>
constset Usage : inline uint { SAMPLED = 1, RENDER_TARGET = 2 }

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

struct ShaderSource { ZString vertex, fragment; }
struct ShaderWords
{
	uint* vertex;
	usz vertex_count;
	uint* fragment;
	usz fragment_count;
}

<* Every language a program has its stages in; each backend takes its own. *>
struct ShaderDesc
{
	ShaderSource glsl, glsl_es, hlsl;
	ShaderWords spirv;
	ZString label;
}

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

struct PassDesc
{
	uint color_count;
	ColorAttachment[MAX_COLOR_ATTACHMENTS] colors;
	DepthAttachment depth;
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
}

constset HlslOptimization : inline CInt { FULL = 0, FAST_COMPILE = 1 }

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

struct DeviceDesc
{
	Backend backend;
	GlHooks* gl;
	bool debug;
	bool software;
	ShaderCache* shader_cache;
	HlslOptimization hlsl_optimization;
}

// --- What a device can do -----------------------------------------------------

constset FormatFlag : inline char { SAMPLED = 1, FILTERABLE = 2, RENDER_TARGET = 4, BLENDABLE = 8, GENERATE_MIPS = 16 }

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
}

constset Feature : inline uint
{
	SAMPLER_BORDER = 1,
	SAMPLER_LOD_BIAS = 2,
	COMPRESSED_PARTIAL_BLOCKS = 4,
	RENDER_TARGET_ORIGIN_BOTTOM_LEFT = 8,
	TIMESTAMPS = 16,
}

struct Caps
{
	Limits limits;
	uint features;
	FormatSupport[Format.COUNT] formats;
}

struct Memory { ulong total_kib, available_kib, evictions, evicted_kib; }

<* Nanoseconds from the first mark of a finished frame; bit n of kept: mark n was reached. *>
struct Timings
{
	ulong[MAX_TIMESTAMPS] marks;
	uint kept;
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
extern fn Result fx_rhi_device_open(DeviceDesc* desc, Device* out);

<* The backends this build can open, NONE among them. *>
fn Backend[] available()
{
	usz count;
	Backend* all = fx_rhi_available(&count);
	return all[:count];
}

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

// --- Resources ----------------------------------------------------------------

extern fn Result fx_rhi_create_buffer(Device device, BufferDesc* desc, Buffer* out);
extern fn void Device.destroy_buffer(self, Buffer buffer) @cname("fx_rhi_destroy_buffer");
extern fn Result fx_rhi_update_buffer(Device device, Buffer buffer, usz offset, void* bytes, usz size);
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
extern fn void Device.destroy_pipeline(self, Pipeline pipeline) @cname("fx_rhi_destroy_pipeline");
extern fn Result fx_rhi_create_surface(Device device, SurfaceDesc* desc, Surface* out);
extern fn void Device.destroy_surface(self, Surface surface) @cname("fx_rhi_destroy_surface");
extern fn Result fx_rhi_resize_surface(Device device, Surface surface, uint width, uint height);
extern fn Result fx_rhi_surface_size(Device device, Surface surface, uint* width, uint* height);
extern fn Result fx_rhi_set_present_mode(Device device, Surface surface, PresentMode mode);
extern fn Result fx_rhi_present(Device device, Surface surface);

fn Buffer? Device.create_buffer(self, BufferDesc* desc)
{
	Buffer out;
	check(fx_rhi_create_buffer(self, desc, &out))!;
	return out;
}
fn void? Device.update_buffer(self, Buffer buffer, usz offset, char[] bytes) => check(fx_rhi_update_buffer(self, buffer, offset, bytes.ptr, bytes.len));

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

// --- Recording ----------------------------------------------------------------

constset CommandKind : inline uint
{
	BEGIN_PASS = 0, END_PASS, SET_PIPELINE, SET_VIEWPORT, SET_SCISSOR, SET_VERTEX_BUFFER, SET_INDEX_BUFFER,
	SET_UNIFORM_BUFFER, SET_TEXTURE, DRAW, DRAW_INDEXED, GENERATE_MIPS, TIMESTAMP,
}

<* One command, 48 bytes. slot: the vertex, uniform or texture slot, an index
   buffer's format, a timestamp's mark, a scissor's 1 (rect) or 0 (none).
   A recorded begin_pass keeps a copy of *pass. *>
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
		Viewport viewport;
		Rect scissor;
		PassDesc* pass;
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

<* Start a frame's list, emptying the last. *>
extern fn void Device.begin(self) @cname("fx_rhi_begin");
extern fn void fx_rhi_record(Device device, Command* commands, usz count);
extern fn Result fx_rhi_submit(Device device);

<* Many commands in one call: how a frame is best recorded. *>
fn void Device.record(self, Command[] commands) => fx_rhi_record(self, commands.ptr, commands.len);
<* Check the list, hand it to the backend and empty it, refused or not. *>
fn void? Device.submit(self) => check(fx_rhi_submit(self));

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

// SPDX-License-Identifier: MIT OR Apache-2.0
// The C3 module beyond drawing, on each Direct3D and Vulkan card this machine
// has: dispatches and storage, indirect and mesh draws, bindless tables, the
// compute queue, shading rates from a picture, the pipeline cache and HDR
// surfaces, each read back where the caps say the device has it and refused
// where they say it has not. The shaders are the files in
// Data/Base/Shaders/Tests. Run with
// `zig build test-c3 -Dc3c=<path>`.
module fluxion::rhi::compute_tests;
import fluxion::rhi;
import std::io;
import std::thread;

const uint SIDE = 64;                 // the targets drawn into
const uint COLUMNS = 4;               // columns-mesh's, and the vertex columns', across SIDE
const uint COLUMN_WIDTH = SIDE / COLUMNS;
const uint GROUP = 64;                // the threads of fill's and scale's workgroups
const uint RAMP = 16;                 // ramp's level, 8x8 groups of it
const uint RAMP_GROUPS = RAMP / 8;
const uint BIAS = 7;                  // fill's uniform
const char WHITE = 0xFF;
const uint WS_POPUP = 0x8000_0000;
const uint SWP_NOMOVE = 0x0002;       // SetWindowPos keeps the place, order and focus
const uint SWP_NOZORDER = 0x0004;
const uint SWP_NOACTIVATE = 0x0010;

// HLSL as text, closed by a zero; SPIR-V aligned to its words.
const char[*] FILL_HLSL = $embed("../../../Data/Base/Shaders/Tests/fill.hlsl") +++ (char[1]){0};
const char[*] SCALE_HLSL = $embed("../../../Data/Base/Shaders/Tests/scale.hlsl") +++ (char[1]){0};
const char[*] ARGUMENTS_HLSL = $embed("../../../Data/Base/Shaders/Tests/arguments.hlsl") +++ (char[1]){0};
const char[*] RAMP_HLSL = $embed("../../../Data/Base/Shaders/Tests/ramp.hlsl") +++ (char[1]){0};
const char[*] POSITION_VERTEX_HLSL = $embed("../../../Data/Base/Shaders/Tests/position-vertex.hlsl") +++ (char[1]){0};
const char[*] FULLSCREEN_VERTEX_HLSL = $embed("../../../Data/Base/Shaders/Tests/fullscreen-vertex.hlsl") +++ (char[1]){0};
const char[*] WHITE_PIXEL_HLSL = $embed("../../../Data/Base/Shaders/Tests/white-pixel.hlsl") +++ (char[1]){0};
const char[*] COUNT_PIXEL_HLSL = $embed("../../../Data/Base/Shaders/Tests/count-pixel.hlsl") +++ (char[1]){0};
const char[*] BINDLESS_PIXEL_HLSL = $embed("../../../Data/Base/Shaders/Tests/bindless-pixel.hlsl") +++ (char[1]){0};
char[*] fill_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/fill.spv");
char[*] scale_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/scale.spv");
char[*] arguments_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/arguments.spv");
char[*] ramp_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/ramp.spv");
char[*] position_vertex_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/position-vertex.spv");
char[*] fullscreen_vertex_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/fullscreen-vertex.spv");
char[*] white_pixel_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/white-pixel.spv");
char[*] count_pixel_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/count-pixel.spv");
char[*] bindless_pixel_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/bindless-pixel.spv");
char[*] ray_query_dxil = $embed("../../../Data/Base/Shaders/Tests/ray-query.dxil");
char[*] columns_mesh_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/columns-mesh.spv");
char[*] columns_task_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/columns-task.spv");
char[*] columns_mesh_task_spv @align(4) = $embed("../../../Data/Base/Shaders/Tests/columns-mesh-task.spv");
char[*] fill_dxil = $embed("../../../Data/Base/Shaders/Tests/fill.dxil");
char[*] white_pixel_dxil = $embed("../../../Data/Base/Shaders/Tests/white-pixel.dxil");
char[*] columns_mesh_dxil = $embed("../../../Data/Base/Shaders/Tests/columns-mesh.dxil");
char[*] columns_task_dxil = $embed("../../../Data/Base/Shaders/Tests/columns-task.dxil");
char[*] columns_mesh_task_dxil = $embed("../../../Data/Base/Shaders/Tests/columns-mesh-task.dxil");

extern fn void* create_window(uint ex_style, ZString class_name, ZString title, uint style, int x, int y, int width, int height,
                              void* parent, void* menu, void* instance, void* parameter) @cname("CreateWindowExA");
extern fn bool destroy_window(void* window) @cname("DestroyWindow");
extern fn bool set_window_pos(void* window, void* after, int x, int y, int width, int height, uint flags) @cname("SetWindowPos");

// ---- Helpers -----------------------------------------------------------------

char[SIDE * SIDE * 4] pixels;

fn uint* words(char[] bytes) => (uint*)bytes.ptr;
fn bool has(rhi::Device device, uint feature) => (device.caps().features & feature) != 0;

fn rhi::Pipeline compute_pipeline(rhi::Device device, ZString hlsl, char[] spirv)
{
	rhi::Shader shader = device.create_shader(&&(rhi::ShaderDesc){
		.hlsl = { .compute = hlsl }, .spirv = { .compute = words(spirv), .compute_count = spirv.len / 4 } })!!;
	defer device.destroy_shader(shader);
	return device.create_compute_pipeline(&&(rhi::ComputePipelineDesc){ .shader = shader })!!;
}

// One RGBA8 target; no vertex buffers, or with positions a float2 from slot 0.
fn rhi::Pipeline draw_pipeline(rhi::Device device, rhi::ShaderDesc* desc, bool positions = false)
{
	rhi::Shader shader = device.create_shader(desc)!!;
	defer device.destroy_shader(shader);
	rhi::VertexAttribute position = { 0, rhi::VertexFormat.FLOAT2, 0, 0 };
	rhi::VertexBufferLayout layout = { 8, rhi::VertexStep.PER_VERTEX };
	rhi::PipelineDesc pipeline = { .shader = shader, .color_formats[0] = rhi::Format.RGBA8_UNORM };
	if (positions)
	{
		pipeline.attributes = &position;
		pipeline.attribute_count = 1;
		pipeline.buffers = &layout;
		pipeline.buffer_count = 1;
	}
	return device.create_pipeline(&pipeline)!!;
}

fn rhi::Buffer buffer_of(rhi::Device device, rhi::BufferKind kind, uint usage, usz size, void* data = null)
{
	return device.create_buffer(&&(rhi::BufferDesc){ .kind = kind, .usage = usage, .size = size, .data = data, .data_size = data ? size : 0 })!!;
}

fn rhi::Buffer storage(rhi::Device device, usz size, uint usage = 0, void* data = null)
	=> buffer_of(device, rhi::BufferKind.STORAGE, usage, size, data);

fn rhi::Texture target(rhi::Device device)
{
	return device.create_texture(&&(rhi::TextureDesc){
		.width = SIDE, .height = SIDE, .format = rhi::Format.RGBA8_UNORM, .usage = rhi::Usage.RENDER_TARGET | rhi::Usage.SAMPLED })!!;
}

fn uint read_word(rhi::Device device, rhi::Buffer buffer, usz offset = 0)
{
	uint word = 0xDEAD_BEEF;
	device.read_buffer(buffer, offset, ((char*)&word)[:uint::size])!!;
	return word;
}

fn char* pixel(uint x, uint y, uint width = SIDE) => &pixels[((usz)y * width + x) * 4];

// A bit per column of the target drawn white, halfway down.
fn uint white_columns(rhi::Device device, rhi::Texture texture)
{
	device.read_texture(texture, &&(rhi::Subresource){}, &pixels)!!;
	uint bits;
	for (uint column = 0; column < COLUMNS; column++)
	{
		char* at = pixel(column * COLUMN_WIDTH + COLUMN_WIDTH / 2, SIDE / 2);
		if (at[0] == WHITE && at[1] == WHITE && at[2] == WHITE) bits |= 1u << column;
	}
	return bits;
}

// ---- Compute -----------------------------------------------------------------

// Two groups store index * 3 + bias and count themselves with an atomic.
fn void a_dispatch_fills_a_buffer(rhi::Device device)
{
	const uint GROUPS = 2;
	const uint FILLED = GROUPS * GROUP;
	uint[4] zero;
	uint[4] bias = { BIAS, 0, 0, 0 };
	rhi::Pipeline fill = compute_pipeline(device, (ZString)&FILL_HLSL, &fill_spv);
	rhi::Buffer values = storage(device, FILLED * 4);
	rhi::Buffer counter = storage(device, 4, data: &zero);
	rhi::Buffer look = buffer_of(device, rhi::BufferKind.UNIFORM, 0, bias.len * 4, &bias);
	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(values, rhi::Access.STORAGE), rhi::barrier_buffer(counter, rhi::Access.STORAGE),
		rhi::set_pipeline(fill), rhi::set_uniform_buffer(0, look),
		rhi::set_storage_buffer(0, values), rhi::set_storage_buffer(1, counter),
		rhi::dispatch(GROUPS),
		rhi::barrier_buffer(values, rhi::Access.READ), rhi::barrier_buffer(counter, rhi::Access.READ),
	});
	device.submit()!!;
	rhi::Readback later = device.read_buffer_later(values, 0, FILLED * 4)!!;
	rhi::Readback dropped = device.read_buffer_later(values, 4, 4)!!;
	uint[FILLED] got;
	device.read_buffer(values, 0, ((char*)&got)[:got.len * 4])!!;
	foreach (i, word : got) assert(word == i * 3 + BIAS, "fill's value %d", i);
	assert(read_word(device, counter) == FILLED);
	// read_buffer waited for everything: the copy behind the dispatch is made.
	uint[FILLED] taken;
	assert(device.take_readback(later, ((char*)&taken)[:taken.len * 4]) && taken == got);
	assert(!device.take_readback(later, ((char*)&taken)[:taken.len * 4]));
	device.drop_readback(dropped);

	// A write to a buffer still in READ is refused.
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::set_pipeline(fill), rhi::set_storage_buffer(0, values), rhi::set_storage_buffer(1, counter), rhi::dispatch(1) });
	assert(@catch(device.submit()) == rhi::INVALID_ARGUMENT);

	device.destroy_buffer(values);
	device.destroy_buffer(counter);
	device.destroy_buffer(look);
	device.destroy_pipeline(fill);
}

// ramp writes a level as a storage texture, read back as pixels.
fn void a_dispatch_writes_a_texture(rhi::Device device)
{
	rhi::Caps* caps = device.caps();
	if (!caps.limits.max_storage_textures || !(caps.formats[rhi::Format.RGBA8_UNORM].flags & rhi::FormatFlag.STORAGE)) return;
	rhi::Pipeline ramp = compute_pipeline(device, (ZString)&RAMP_HLSL, &ramp_spv);
	rhi::Texture image = device.create_texture(&&(rhi::TextureDesc){
		.width = RAMP, .height = RAMP, .format = rhi::Format.RGBA8_UNORM, .usage = rhi::Usage.STORAGE | rhi::Usage.SAMPLED })!!;
	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_texture(image, rhi::Access.STORAGE), rhi::set_pipeline(ramp), rhi::set_storage_texture(0, image),
		rhi::dispatch(RAMP_GROUPS, RAMP_GROUPS), rhi::barrier_texture(image, rhi::Access.READ),
	});
	device.submit()!!;
	device.read_texture(image, &&(rhi::Subresource){}, pixels[:RAMP * RAMP * 4])!!;
	char* right = pixel(RAMP - 1, 0, RAMP);
	char* low = pixel(0, RAMP - 1, RAMP);
	assert(right[0] == WHITE && right[1] == 0 && right[3] == WHITE && low[0] == 0 && low[1] == WHITE);
	device.destroy_texture(image);
	device.destroy_pipeline(ramp);
}

// count-pixel counts the pixels of a full-screen triangle into storage bound inside the pass.
fn void a_draw_writes_storage(rhi::Device device)
{
	uint[4] zero;
	rhi::Texture texture = target(device);
	rhi::PassDesc pass = rhi::pass_to_texture(texture);
	rhi::Buffer counter = storage(device, 4, data: &zero);
	if (has(device, rhi::Feature.GRAPHICS_STORAGE))
	{
		rhi::Pipeline count = draw_pipeline(device, &&(rhi::ShaderDesc){
			.hlsl = { .vertex = (ZString)&FULLSCREEN_VERTEX_HLSL, .fragment = (ZString)&COUNT_PIXEL_HLSL },
			.spirv = { .vertex = words(&fullscreen_vertex_spv), .vertex_count = fullscreen_vertex_spv.len / 4,
			           .fragment = words(&count_pixel_spv), .fragment_count = count_pixel_spv.len / 4 } });
		device.begin();
		device.record(&&(rhi::Command[*]){
			rhi::barrier_buffer(counter, rhi::Access.STORAGE),
			rhi::begin_pass(&pass), rhi::set_pipeline(count), rhi::set_storage_buffer(0, counter), rhi::draw(3), rhi::end_pass(),
			rhi::barrier_buffer(counter, rhi::Access.READ),
		});
		device.submit()!!;
		assert(read_word(device, counter) == SIDE * SIDE);
		device.destroy_pipeline(count);
	}
	else
	{
		device.begin();
		device.record(&&(rhi::Command[*]){ rhi::begin_pass(&pass), rhi::set_storage_buffer(0, counter), rhi::end_pass() });
		assert(@catch(device.submit()) == rhi::UNSUPPORTED);
	}
	device.destroy_buffer(counter);
	device.destroy_texture(texture);
}

// ---- Indirect ----------------------------------------------------------------

// Six vertices a column, the columns one after another: a draw's first vertex picks its column.
fn rhi::Buffer columns_of(rhi::Device device)
{
	const uint CORNERS = 6;
	float[2][CORNERS] corners = { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 0, 1 } };
	float[2][COLUMNS * CORNERS] positions;
	for (uint column = 0; column < COLUMNS; column++)
	{
		for (uint corner = 0; corner < CORNERS; corner++)
		{
			positions[column * CORNERS + corner][0] = (column + corners[corner][0]) / COLUMNS * 2.0f - 1.0f;
			positions[column * CORNERS + corner][1] = corners[corner][1] * 2.0f - 1.0f;
		}
	}
	return buffer_of(device, rhi::BufferKind.VERTEX, 0, positions.len * 8, &positions);
}

// arguments writes four draws (a column each), a count of two and a dispatch of
// three groups: drawn all, as many as the count says, from arguments the CPU
// wrote by index, and dispatched.
fn void indirect_commands_read_their_arguments(rhi::Device device)
{
	const uint DRAW_BYTES = rhi::DrawArguments::size;
	const uint INDEXED_GROUPS = 3;
	rhi::DrawIndexedArguments third = { 6, 1, 12, 0, 0 }; // indices 12..17: column 2
	rhi::Buffer typed = buffer_of(device, rhi::BufferKind.VERTEX, rhi::BufferUsage.INDIRECT, rhi::DrawIndexedArguments::size, &third);
	if (!has(device, rhi::Feature.INDIRECT))
	{
		device.begin();
		device.record(&&(rhi::Command[*]){ rhi::draw_indirect(typed) });
		assert(@catch(device.submit()));
		device.destroy_buffer(typed);
		return;
	}
	uint[4] zero;
	rhi::DispatchArguments no_groups;
	rhi::Pipeline arguments = compute_pipeline(device, (ZString)&ARGUMENTS_HLSL, &arguments_spv);
	rhi::Pipeline fill = compute_pipeline(device, (ZString)&FILL_HLSL, &fill_spv);
	rhi::Pipeline columns = draw_pipeline(device, &&(rhi::ShaderDesc){
		.hlsl = { .vertex = (ZString)&POSITION_VERTEX_HLSL, .fragment = (ZString)&WHITE_PIXEL_HLSL },
		.spirv = { .vertex = words(&position_vertex_spv), .vertex_count = position_vertex_spv.len / 4,
		           .fragment = words(&white_pixel_spv), .fragment_count = white_pixel_spv.len / 4 } }, true);
	rhi::Texture texture = target(device);
	rhi::PassDesc pass = rhi::pass_to_texture(texture);
	rhi::Buffer corners = columns_of(device);
	rhi::Buffer draws = storage(device, COLUMNS * DRAW_BYTES, rhi::BufferUsage.INDIRECT);
	rhi::Buffer count = storage(device, 4, rhi::BufferUsage.INDIRECT);
	rhi::Buffer dispatch = storage(device, rhi::DispatchArguments::size, rhi::BufferUsage.INDIRECT, &no_groups);
	rhi::Buffer values = storage(device, INDEXED_GROUPS * GROUP * 4);
	rhi::Buffer counter = storage(device, 4, data: &zero);
	rhi::Buffer look = buffer_of(device, rhi::BufferKind.UNIFORM, 0, zero.len * 4, &zero);
	ushort[COLUMNS * 6] indices;
	foreach (i, &index : indices) *index = (ushort)i;
	rhi::Buffer index = buffer_of(device, rhi::BufferKind.INDEX, 0, indices.len * 2, &indices);

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(draws, rhi::Access.STORAGE), rhi::barrier_buffer(count, rhi::Access.STORAGE), rhi::barrier_buffer(dispatch, rhi::Access.STORAGE),
		rhi::set_pipeline(arguments), rhi::set_storage_buffer(0, draws), rhi::set_storage_buffer(1, count), rhi::set_storage_buffer(2, dispatch),
		rhi::dispatch(1),
		rhi::barrier_buffer(draws, rhi::Access.READ), rhi::barrier_buffer(count, rhi::Access.READ), rhi::barrier_buffer(dispatch, rhi::Access.READ),
		rhi::begin_pass(&pass), rhi::set_pipeline(columns), rhi::set_vertex_buffer(0, corners),
		rhi::draw_indirect(draws, 0, COLUMNS, DRAW_BYTES), rhi::end_pass(),
	});
	device.submit()!!;
	assert(white_columns(device, texture) == 0xF);

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::begin_pass(&pass), rhi::set_pipeline(columns), rhi::set_vertex_buffer(0, corners),
		rhi::draw_indirect(draws, 0, COLUMNS, DRAW_BYTES, count), rhi::end_pass(),
	});
	if (has(device, rhi::Feature.INDIRECT_COUNT))
	{
		device.submit()!!;
		assert(white_columns(device, texture) == 0x3);
	}
	else
	{
		assert(@catch(device.submit()) == rhi::UNSUPPORTED);
	}

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::begin_pass(&pass), rhi::set_pipeline(columns), rhi::set_vertex_buffer(0, corners), rhi::set_index_buffer(index),
		rhi::draw_indexed_indirect(typed), rhi::end_pass(),
	});
	device.submit()!!;
	assert(white_columns(device, texture) == 0x4);

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(values, rhi::Access.STORAGE), rhi::barrier_buffer(counter, rhi::Access.STORAGE),
		rhi::set_pipeline(fill), rhi::set_uniform_buffer(0, look), rhi::set_storage_buffer(0, values), rhi::set_storage_buffer(1, counter),
		rhi::dispatch_indirect(dispatch), rhi::barrier_buffer(counter, rhi::Access.READ),
	});
	device.submit()!!;
	assert(read_word(device, counter) == INDEXED_GROUPS * GROUP);

	foreach (buffer : (rhi::Buffer[*]){ typed, corners, draws, count, dispatch, values, counter, look, index }) device.destroy_buffer(buffer);
	device.destroy_pipeline(arguments);
	device.destroy_pipeline(fill);
	device.destroy_pipeline(columns);
	device.destroy_texture(texture);
}

// ---- Mesh shaders ------------------------------------------------------------

// columns-mesh draws a column a workgroup; behind columns-task, two from the
// third on; and indirectly, as many groups as a buffer says.
fn void meshlets_draw(rhi::Device device)
{
	rhi::ShaderDesc mesh = {
		.spirv = { .fragment = words(&white_pixel_spv), .fragment_count = white_pixel_spv.len / 4,
		           .mesh = words(&columns_mesh_spv), .mesh_count = columns_mesh_spv.len / 4 },
		.dxil = { .fragment = &white_pixel_dxil, .fragment_size = white_pixel_dxil.len, .mesh = &columns_mesh_dxil, .mesh_size = columns_mesh_dxil.len },
	};
	if (!has(device, rhi::Feature.MESH_SHADERS))
	{
		assert(@catch(device.create_shader(&mesh)) == rhi::UNSUPPORTED);
		return;
	}
	rhi::ShaderDesc tasked = {
		.spirv = { .fragment = words(&white_pixel_spv), .fragment_count = white_pixel_spv.len / 4,
		           .task = words(&columns_task_spv), .task_count = columns_task_spv.len / 4,
		           .mesh = words(&columns_mesh_task_spv), .mesh_count = columns_mesh_task_spv.len / 4 },
		.dxil = { .fragment = &white_pixel_dxil, .fragment_size = white_pixel_dxil.len, .task = &columns_task_dxil, .task_size = columns_task_dxil.len,
		          .mesh = &columns_mesh_task_dxil, .mesh_size = columns_mesh_task_dxil.len },
	};
	assert(rhi::shader_stages(&tasked) == rhi::Stage.FRAGMENT | rhi::Stage.TASK | rhi::Stage.MESH);
	rhi::Pipeline plain = draw_pipeline(device, &mesh);
	rhi::Pipeline behind = draw_pipeline(device, &tasked);
	rhi::Texture texture = target(device);
	rhi::PassDesc pass = rhi::pass_to_texture(texture);
	rhi::DispatchArguments two = { 2, 1, 1 };
	rhi::Buffer groups = buffer_of(device, rhi::BufferKind.VERTEX, rhi::BufferUsage.INDIRECT, rhi::DispatchArguments::size, &two);

	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::begin_pass(&pass), rhi::set_pipeline(plain), rhi::draw_mesh(COLUMNS), rhi::end_pass() });
	device.submit()!!;
	assert(white_columns(device, texture) == 0xF);
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::begin_pass(&pass), rhi::set_pipeline(behind), rhi::draw_mesh(1), rhi::end_pass() });
	device.submit()!!;
	assert(white_columns(device, texture) == 0xC);
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::begin_pass(&pass), rhi::set_pipeline(plain), rhi::draw_mesh_indirect(groups), rhi::end_pass() });
	device.submit()!!;
	assert(white_columns(device, texture) == 0x3);

	device.destroy_buffer(groups);
	device.destroy_texture(texture);
	device.destroy_pipeline(plain);
	device.destroy_pipeline(behind);
}

// ---- Bindless ----------------------------------------------------------------

// Four one-texel textures in a table; the uniform picks which is drawn.
fn void a_table_picks_by_index(rhi::Device device)
{
	const uint TEXTURES = 4;
	const uint SAMPLERS = 2;
	rhi::BindlessDesc desc = { .textures = TEXTURES, .samplers = SAMPLERS };
	if (!has(device, rhi::Feature.BINDLESS))
	{
		assert(@catch(device.create_bindless(&desc)) == rhi::UNSUPPORTED);
		return;
	}
	rhi::Bindless table = device.create_bindless(&desc)!!;
	char[4][TEXTURES] colors = { { WHITE, 0, 0, WHITE }, { 0, WHITE, 0, WHITE }, { 0, 0, WHITE, WHITE }, { WHITE, WHITE, WHITE, WHITE } };
	rhi::Texture[TEXTURES] textures;
	foreach (i, &texture : textures)
	{
		*texture = device.create_texture(&&(rhi::TextureDesc){
			.width = 1, .height = 1, .format = rhi::Format.RGBA8_UNORM, .data = &colors[i], .data_size = 4, .row_pitch = 4 })!!;
		device.bindless_texture(table, (uint)i, *texture)!!;
	}
	rhi::Sampler[SAMPLERS] samplers;
	foreach (i, &sampler : samplers)
	{
		*sampler = device.create_sampler(&&(rhi::SamplerDesc){})!!;
		device.bindless_sampler(table, (uint)i, *sampler)!!;
	}
	assert(@catch(device.bindless_texture(table, TEXTURES, textures[0])) == rhi::INVALID_ARGUMENT);

	rhi::Pipeline picked = draw_pipeline(device, &&(rhi::ShaderDesc){
		.hlsl = { .vertex = (ZString)&FULLSCREEN_VERTEX_HLSL, .fragment = (ZString)&BINDLESS_PIXEL_HLSL },
		.spirv = { .vertex = words(&fullscreen_vertex_spv), .vertex_count = fullscreen_vertex_spv.len / 4,
		           .fragment = words(&bindless_pixel_spv), .fragment_count = bindless_pixel_spv.len / 4 } });
	uint[4] pick = { 2, 1, 0, 0 };
	rhi::Buffer look = buffer_of(device, rhi::BufferKind.UNIFORM, 0, pick.len * 4, &pick);
	rhi::Texture texture = target(device);
	rhi::PassDesc pass = rhi::pass_to_texture(texture);
	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::begin_pass(&pass), rhi::set_pipeline(picked), rhi::set_bindless(table), rhi::set_uniform_buffer(0, look), rhi::draw(3), rhi::end_pass(),
	});
	device.submit()!!;
	device.read_texture(texture, &&(rhi::Subresource){}, &pixels)!!;
	assert(pixel(SIDE / 2, SIDE / 2)[:4] == colors[2][..]);

	device.destroy_texture(texture);
	device.destroy_buffer(look);
	device.destroy_pipeline(picked);
	device.destroy_bindless(table);
	foreach (sampler : samplers) device.destroy_sampler(sampler);
	foreach (each : textures) device.destroy_texture(each);
}

// ---- The compute queue -------------------------------------------------------

// fill on the compute queue; scale on the graphics queue after its fence; the
// CPU waits for the second fence and reads what both did.
fn void the_compute_queue_runs_beside(rhi::Device device)
{
	if (!has(device, rhi::Feature.ASYNC_COMPUTE))
	{
		device.begin();
		assert(@catch(device.submit_to(rhi::Queue.COMPUTE)) == rhi::UNSUPPORTED);
		return;
	}
	uint[4] zero;
	uint[4] bias = { BIAS, 0, 0, 0 };
	rhi::Pipeline fill = compute_pipeline(device, (ZString)&FILL_HLSL, &fill_spv);
	rhi::Pipeline scale = compute_pipeline(device, (ZString)&SCALE_HLSL, &scale_spv);
	rhi::Buffer values = storage(device, GROUP * 4);
	rhi::Buffer counter = storage(device, 4, data: &zero);
	rhi::Buffer doubled = storage(device, GROUP * 4);
	rhi::Buffer look = buffer_of(device, rhi::BufferKind.UNIFORM, 0, bias.len * 4, &bias);

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(values, rhi::Access.STORAGE), rhi::barrier_buffer(counter, rhi::Access.STORAGE),
		rhi::set_pipeline(fill), rhi::set_uniform_buffer(0, look), rhi::set_storage_buffer(0, values), rhi::set_storage_buffer(1, counter),
		rhi::dispatch(1), rhi::barrier_buffer(values, rhi::Access.READ), rhi::barrier_buffer(counter, rhi::Access.READ),
	});
	rhi::Fence filled = device.submit_to(rhi::Queue.COMPUTE)!!;
	assert(filled != (rhi::Fence)0);

	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(values, rhi::Access.STORAGE), rhi::barrier_buffer(doubled, rhi::Access.STORAGE),
		rhi::set_pipeline(scale), rhi::set_storage_buffer(0, values), rhi::set_storage_buffer(1, doubled),
		rhi::dispatch(1), rhi::barrier_buffer(values, rhi::Access.READ), rhi::barrier_buffer(doubled, rhi::Access.READ),
	});
	rhi::Fence scaled = device.submit_to(rhi::Queue.GRAPHICS, filled)!!;
	device.wait_fence(scaled)!!;
	assert(device.fence_reached(scaled) && device.fence_reached(filled));
	assert(read_word(device, doubled) == 2 * BIAS && read_word(device, doubled, (GROUP - 1) * 4) == 2 * ((GROUP - 1) * 3 + BIAS));
	assert(read_word(device, counter) == GROUP);

	foreach (buffer : (rhi::Buffer[*]){ values, counter, doubled, look }) device.destroy_buffer(buffer);
	device.destroy_pipeline(fill);
	device.destroy_pipeline(scale);
}

// ---- The pipeline cache ------------------------------------------------------

// A cache in memory, which tells what the backend keeps there of its own (a
// pipeline cache, under a magic of "FX") from compiled shaders.
const uint KEPT = 16;
const uint KEY = 32;

struct MemoryCache
{
	char[KEY][KEPT] keys;
	char*[KEPT] bytes;
	usz[KEPT] sizes;
	uint count, pipeline_hits, pipeline_stores;
}

fn bool is_pipelines(char* bytes, usz size) => size > 2 && bytes[0] == 'F' && bytes[1] == 'X';

fn uint slot_of(MemoryCache* cache, char* key)
{
	for (uint slot = 0; slot < cache.count; slot++)
	{
		if (cache.keys[slot][..] == key[:KEY]) return slot;
	}
	return cache.count;
}

fn bool cache_load(void* context, char* key, void** bytes, usz* size)
{
	MemoryCache* cache = context;
	uint slot = slot_of(cache, key);
	if (slot == cache.count) return false;
	if (is_pipelines(cache.bytes[slot], cache.sizes[slot])) cache.pipeline_hits++;
	*bytes = cache.bytes[slot];
	*size = cache.sizes[slot];
	return true;
}

fn void cache_store(void* context, char* key, void* bytes, usz size)
{
	MemoryCache* cache = context;
	uint slot = slot_of(cache, key);
	if (slot == KEPT) return;
	if (slot == cache.count)
	{
		cache.count++;
	}
	else
	{
		mem::free(cache.bytes[slot]);
	}
	cache.keys[slot][..] = key[:KEY];
	cache.bytes[slot] = mem::malloc((sz)size);
	mem::copy(cache.bytes[slot], bytes, (sz)size);
	cache.sizes[slot] = size;
	if (is_pipelines(bytes, size)) cache.pipeline_stores++;
}

// A pipeline made, kept at close and found by the next device, from SPIR-V and
// DXIL, so nothing else is compiled into the cache.
fn void pipelines_are_kept(rhi::DeviceDesc opened)
{
	MemoryCache kept;
	rhi::ShaderCache cache = { .context = &kept, .load = &cache_load, .store = &cache_store };
	opened.shader_cache = &cache;
	for (uint round = 0; round < 2; round++)
	{
		rhi::Device device = rhi::open(&opened)!!;
		rhi::Shader shader = device.create_shader(&&(rhi::ShaderDesc){
			.spirv = { .compute = words(&fill_spv), .compute_count = fill_spv.len / 4 },
			.dxil = { .compute = &fill_dxil, .compute_size = fill_dxil.len } })!!;
		device.create_compute_pipeline(&&(rhi::ComputePipelineDesc){ .shader = shader })!!;
		device.close();
		assert(round == 0 ? kept.pipeline_hits == 0 && kept.pipeline_stores >= 1 : kept.pipeline_hits >= 1);
	}
	for (uint slot = 0; slot < kept.count; slot++) mem::free(kept.bytes[slot]);
}

// An HLSL stage compiled ahead with no device, into the cache a device reads,
// once; off Windows there is no compiler to do it.
fn void hlsl_is_compiled_ahead() @test
{
	MemoryCache kept;
	rhi::ShaderCache cache = { .context = &kept, .load = &cache_load, .store = &cache_store };
	ZString pixel = "float4 main() : SV_Target { return float4(1, 0, 0, 1); }";
	fault refused = @catch(rhi::hlsl_precompile(&cache, "ps_5_0", pixel));
	if (refused)
	{
		assert(refused == rhi::UNSUPPORTED);
		return;
	}
	assert(kept.count == 1);
	rhi::hlsl_precompile(&cache, "ps_5_0", pixel)!!;
	assert(kept.count == 1);
	assert(@catch(rhi::hlsl_precompile(&cache, "ps_5_0", "this is not hlsl")) == rhi::SHADER_FAILED);
	assert(kept.count == 1);
	for (uint slot = 0; slot < kept.count; slot++) mem::free(kept.bytes[slot]);
}

// ---- HDR surfaces ------------------------------------------------------------

// sRGB always; each colour space the display takes now, set, cleared into and
// presented, in the format it says.
fn void a_surface_changes_colour_space(rhi::Device device)
{
	void* window = create_window(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, null, null, null, null);
	assert(window != null);
	defer destroy_window(window);
	rhi::Surface surface = device.create_surface(&&(rhi::SurfaceDesc){ .native_window = (uptr)window, .width = SIDE, .height = SIDE })!!;
	defer device.destroy_surface(surface);
	uint spaces = device.surface_color_spaces(surface);
	assert(spaces & 1u << rhi::ColorSpace.SRGB);
	if (!has(device, rhi::Feature.HDR)) assert(spaces == 1u << rhi::ColorSpace.SRGB);
	rhi::Format[3] formats = { rhi::Format.RGBA8_UNORM, rhi::Format.RGBA16_FLOAT, rhi::Format.RGB10A2_UNORM };
	io::printf("    colour spaces: sRGB");
	for (uint space = rhi::ColorSpace.SCRGB; space <= rhi::ColorSpace.HDR10; space++)
	{
		if (!(spaces & 1u << space))
		{
			assert(@catch(device.set_color_space(surface, (rhi::ColorSpace)space)) == rhi::UNSUPPORTED);
			continue;
		}
		io::printf(space == rhi::ColorSpace.SCRGB ? " scRGB" : " HDR10");
		device.set_color_space(surface, (rhi::ColorSpace)space)!!;
		assert(device.surface_format(surface) == formats[space]);
		rhi::PassDesc pass = rhi::pass_to_surface(surface);
		device.begin();
		device.record(&&(rhi::Command[*]){ rhi::begin_pass(&pass), rhi::end_pass() });
		device.submit()!!;
		device.present(surface)!!;
	}
	io::printn();
	device.set_color_space(surface, rhi::ColorSpace.SRGB)!!;
}

// A device that made a surface and never drew into it closes, its surface's
// size following the window. The Direct3D 12 debug layer is on in this
// process since the Direct3D 12 devices, and NVIDIA's Vulkan driver leaves
// work behind for it to find in vkDestroyDevice where a device made a swap
// chain and never presented.
fn void a_surface_never_drawn_into_closes(rhi::DeviceDesc desc)
{
	const uint HALF = SIDE / 2;
	rhi::Device device = rhi::open(&desc)!!;
	defer device.close();
	void* window = create_window(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, null, null, null, null);
	assert(window != null);
	defer destroy_window(window);
	rhi::Surface surface = device.create_surface(&&(rhi::SurfaceDesc){ .native_window = (uptr)window, .width = SIDE, .height = SIDE })!!;
	defer device.destroy_surface(surface);
	uint[2] size = device.surface_size(surface)!!;
	assert(size[0] == SIDE && size[1] == SIDE);
	rhi::Format format = device.surface_format(surface);
	assert(format == rhi::Format.RGBA8_UNORM || format == rhi::Format.BGRA8_UNORM);
	assert(set_window_pos(window, null, 0, 0, HALF, HALF, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE));
	device.resize_surface(surface, HALF, HALF)!!;
	size = device.surface_size(surface)!!;
	assert(size[0] == HALF && size[1] == HALF);
}

// ---- Rays --------------------------------------------------------------------

struct Ray { float[3] origin; float nearest; float[3] direction; float farthest; }
struct Hit { float distance; float[2] shares; uint number, triangle, range, front, instance; }

// A triangle built, compacted, moved nearer by a refit and put in a scene
// twice: a ray ahead meets the first, one two to the right the second. On
// Direct3D 12's software device, which traces whatever the card can.
fn void rays_meet_a_triangle_on_the_software_device() @test
{
	const uint RAYS = 2;
	const int PATIENCE = 1000;
	const float FARTHEST = 100;
	rhi::Device? opened = rhi::open(&&(rhi::DeviceDesc){ .backend = rhi::Backend.D3D12, .debug = true, .software = true });
	if (catch opened) return;
	rhi::Device device = opened;
	defer device.close();
	if (!has(device, rhi::Feature.RAY_QUERIES)) return;
	float[3][3] positions = { { 0, 0, 2 }, { 0, 1, 2 }, { 1, 0, 2 } };
	uint[3] corners = { 0, 1, 2 };
	rhi::Buffer vertices = buffer_of(device, rhi::BufferKind.VERTEX, rhi::BufferUsage.RAYS, positions.len * 12, &positions);
	rhi::Buffer indices = buffer_of(device, rhi::BufferKind.INDEX, rhi::BufferUsage.RAYS, corners.len * 4, &corners);
	rhi::RayRange range = { .index_count = corners.len };
	rhi::RayMesh mesh = device.create_ray_mesh(&&(rhi::RayMeshDesc){
		.ranges = &range, .range_count = 1, .vertex_count = positions.len, .index_format = rhi::IndexFormat.U32,
		.flags = rhi::RayFlags.REFITTABLE | rhi::RayFlags.COMPACTABLE })!!;
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::build_ray_mesh(mesh, vertices, indices) });
	device.submit()!!;
	for (int i = 0; i < PATIENCE && !device.ray_mesh_info(mesh)!!.compacted_bytes; i++)
	{
		device.flush()!!;
		thread::sleep_ms(1);
	}
	foreach (&position : positions) (*position)[2] = 1;
	device.update_buffer(vertices, 0, ((char*)&positions)[:positions.len * 12])!!;
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::compact_ray_mesh(mesh), rhi::build_ray_mesh(mesh, vertices, indices, rhi::RayBuild.REFIT) });
	device.submit()!!;

	rhi::RayInstance[RAYS] instances;
	foreach (i, &instance : instances)
	{
		*instance = { .number = (uint)i * 5, .mask = 0xFF, .mesh = device.ray_mesh_info(mesh)!!.address };
		for (usz axis = 0; axis < 3; axis++) instance.transform[axis][axis] = 1;
		instance.transform[0][3] = i * 2.0f;
	}
	rhi::Buffer records = storage(device, RAYS * rhi::RayInstance::size, rhi::BufferUsage.RAYS, &instances);
	rhi::RayScene scene = device.create_ray_scene(&&(rhi::RaySceneDesc){ .capacity = RAYS })!!;
	assert(device.ray_scene_info(scene)!!.bytes > 0);
	rhi::Shader shader = device.create_shader(&&(rhi::ShaderDesc){ .dxil = { .compute = &ray_query_dxil, .compute_size = ray_query_dxil.len } })!!;
	rhi::Pipeline tracer = device.create_compute_pipeline(&&(rhi::ComputePipelineDesc){ .shader = shader })!!;
	uint[4] look = { 0xFF, RAYS, 0, 0 };
	Ray[RAYS] rays = { { { 0.25f, 0.5f, 0 }, 0, { 0, 0, 1 }, FARTHEST }, { { 2.25f, 0.5f, 0 }, 0, { 0, 0, 1 }, FARTHEST } };
	Hit[RAYS] hits;
	rhi::Buffer uniforms = buffer_of(device, rhi::BufferKind.UNIFORM, 0, look.len * 4, &look);
	rhi::Buffer from = storage(device, RAYS * Ray::size, data: &rays);
	rhi::Buffer into = storage(device, RAYS * Hit::size);
	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::build_ray_scene(scene, records, RAYS),
		rhi::barrier_buffer(from, rhi::Access.STORAGE), rhi::barrier_buffer(into, rhi::Access.STORAGE),
		rhi::set_pipeline(tracer), rhi::set_ray_scene(scene), rhi::set_uniform_buffer(0, uniforms),
		rhi::set_storage_buffer(0, from), rhi::set_storage_buffer(1, into), rhi::dispatch(1),
		rhi::barrier_buffer(into, rhi::Access.READ),
	});
	device.submit()!!;
	device.read_buffer(into, 0, ((char*)&hits)[:RAYS * Hit::size])!!;
	foreach (i, hit : hits) assert(hit.distance == 1 && hit.number == i * 5 && hit.instance == i && hit.front == 1, "ray %d", i);
	device.destroy_ray_scene(scene);
	device.destroy_ray_mesh(mesh);
}

// ---- Shading rates -------------------------------------------------------------

// count-pixel runs once for four pixels under a picture of 2x2, and for each in the pass after, which names none.
fn void a_picture_sets_the_shading_rate(rhi::Device device)
{
	const uint MOST_TILES = SIDE / 8;
	uint tile = device.caps().limits.shading_rate_tile;
	rhi::TextureDesc desc = { .width = 1, .height = 1, .format = rhi::Format.R8_UINT, .usage = rhi::Usage.SHADING_RATE };
	if (!has(device, rhi::Feature.SHADING_RATE))
	{
		assert(tile == 0 && @catch(device.create_texture(&desc)) == rhi::UNSUPPORTED);
		return;
	}
	assert(device.caps().limits.shading_rates & 1 << rhi::ShadingRate.SHADE_2X2);
	char[MOST_TILES * MOST_TILES] rates;
	foreach (&rate : rates) *rate = rhi::ShadingRate.SHADE_2X2;
	desc.width = desc.height = (SIDE + tile - 1) / tile;
	assert(desc.width <= MOST_TILES);
	desc.data = &rates;
	desc.data_size = (usz)desc.width * desc.height;
	rhi::Texture picture = device.create_texture(&desc)!!;
	defer device.destroy_texture(picture);
	rhi::Texture texture = target(device);
	defer device.destroy_texture(texture);
	rhi::Pipeline count = draw_pipeline(device, &&(rhi::ShaderDesc){
		.hlsl = { .vertex = (ZString)&FULLSCREEN_VERTEX_HLSL, .fragment = (ZString)&COUNT_PIXEL_HLSL } });
	defer device.destroy_pipeline(count);
	uint zero;
	rhi::Buffer coarse = storage(device, uint::size, data: &zero);
	defer device.destroy_buffer(coarse);
	rhi::Buffer fine = storage(device, uint::size, data: &zero);
	defer device.destroy_buffer(fine);
	rhi::PassDesc plain = rhi::pass_to_texture(texture);
	rhi::PassDesc rated = plain;
	rated.shading_rate = picture;
	device.begin();
	device.record(&&(rhi::Command[*]){
		rhi::barrier_buffer(coarse, rhi::Access.STORAGE), rhi::barrier_buffer(fine, rhi::Access.STORAGE),
		rhi::begin_pass(&rated), rhi::set_pipeline(count), rhi::set_storage_buffer(0, coarse), rhi::draw(3), rhi::end_pass(),
		rhi::begin_pass(&plain), rhi::set_pipeline(count), rhi::set_storage_buffer(0, fine), rhi::draw(3), rhi::end_pass(),
		rhi::barrier_buffer(coarse, rhi::Access.READ), rhi::barrier_buffer(fine, rhi::Access.READ),
	});
	device.submit()!!;
	assert(read_word(device, coarse) == SIDE * SIDE / 4);
	assert(read_word(device, fine) == SIDE * SIDE);
}

// ---- Each card ---------------------------------------------------------------

fn void beyond_drawing_on_each_card() @test
{
	String[*] names = { "compute", "graphics-storage", "indirect", "indirect-count", "mesh", "bindless", "async-compute", "pipeline-cache", "hdr",
	                    "upscale", "shading-rate" };
	foreach (backend : (rhi::Backend[*]){ rhi::Backend.D3D11, rhi::Backend.D3D12, rhi::Backend.VULKAN })
	{
		foreach (adapter : (rhi::Adapter[*]){ rhi::Adapter.HIGH_PERFORMANCE, rhi::Adapter.LOW_POWER })
		{
			rhi::DeviceDesc desc = { .backend = backend, .debug = true, .adapter = adapter };
			rhi::Device? opened = rhi::open(&desc);
			if (catch opened) continue;
			rhi::Device device = opened;
			io::printf("c3: %s on %s\n    has:", device.info().name, device.info().renderer);
			foreach (bit, name : names) if (has(device, rhi::Feature.COMPUTE << (uint)bit)) io::printf(" %s", name);
			io::printn();
			if (!has(device, rhi::Feature.COMPUTE))
			{
				device.close();
				continue;
			}
			a_dispatch_fills_a_buffer(device);
			a_dispatch_writes_a_texture(device);
			a_draw_writes_storage(device);
			indirect_commands_read_their_arguments(device);
			meshlets_draw(device);
			a_table_picks_by_index(device);
			the_compute_queue_runs_beside(device);
			a_picture_sets_the_shading_rate(device);
			a_surface_changes_colour_space(device);
			bool caches = has(device, rhi::Feature.PIPELINE_CACHE);
			device.close();
			if (caches) pipelines_are_kept(desc);
			a_surface_never_drawn_into_closes(desc);
		}
	}
}

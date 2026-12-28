// SPDX-License-Identifier: MIT OR Apache-2.0
// The C3 module on the device that draws nothing: layouts, formats, resources,
// a frame recorded in one call and the refusals. Run with
// `zig build test-c3 -Dc3c=<path>`.
module fluxion::rhi::tests;
import fluxion::rhi;
import std::core::test;

fn void layouts_match_the_c_core() @test
{
	assert(rhi::abi_version() == rhi::ABI_VERSION);
	assert(rhi::Command::size == 48);
	assert(rhi::ColorAttachment::size == 64);
	assert(rhi::PassDesc::size == 560);
	assert(rhi::Caps::size == 220);
	assert(rhi::PipelineDesc::size == 176);
	assert(rhi::TextureDesc::size == 80 && rhi::OutsideTextureDesc::size == 96);
	assert(rhi::DeviceDesc::size == 64 && rhi::VulkanHooks::size == 32 && rhi::NativeDevice::size == 48);
	assert(rhi::BufferDesc::size == 48);
	assert(rhi::ShaderDesc::size == 296);
	assert(rhi::SurfaceDesc::size == 48);
	assert(rhi::ComputePipelineDesc::size == 16 && rhi::BindlessDesc::size == 16);
	assert(rhi::DrawIndexedArguments::size == 20 && rhi::DispatchArguments::size == 12);
	assert(rhi::UpscaleDesc::size == 80);
	assert(rhi::RayRange::size == 16 && rhi::RayMeshDesc::size == 40 && rhi::RaySceneDesc::size == 16);
	assert(rhi::RayInstance::size == 64 && rhi::RayInfo::size == 24);
	rhi::RayInstance instance = { .number = 0x123456, .mask = 0xFF, .flags = rhi::RayInstanceFlags.CUT_OUT };
	assert(((uint*)&instance)[12] == 0xFF12_3456 && ((uint*)&instance)[13] == 0x0800_0000);
	assert(rhi::set_ray_scene((rhi::RayScene)1).kind == (rhi::CommandKind)27);
	assert(rhi::name("").kind == (rhi::CommandKind)28 && rhi::Point::size == 16);
}

fn String kept(rhi::Command* named) => (String)((char*)&named.handle)[:named.slot];

fn void a_name_is_cut_between_letters() @test
{
	String full = "0123456789012345678901234567890123456789";
	assert(full.len == rhi::MAX_NAME);
	rhi::Command c = rhi::name("the sun's shadows");
	assert(kept(&c) == "the sun's shadows");
	c = rhi::name(full);
	assert(kept(&c) == full);
	c = rhi::name("0123456789012345678901234567890123456789.");
	assert(kept(&c) == full);
	c = rhi::name("012345678901234567890123456789012345678\xC3\xA9"); // two bytes, room for one
	assert(kept(&c) == full[:39]);
}

fn void formats_know_their_sizes() @test
{
	assert(rhi::format_describe(rhi::Format.RGBA8_UNORM).block_bytes == 4);
	assert(rhi::format_is_compressed(rhi::Format.BC7_RGBA_UNORM));
	assert(rhi::format_image_bytes(rhi::Format.BC1_RGBA_UNORM, 8, 8) == 32);
	assert(rhi::full_mip_count(256, 64, 1) == 9);
	assert(rhi::vertex_format_size(rhi::VertexFormat.FLOAT3) == 12);
}

fn void none_is_always_there() @test
{
	bool none;
	foreach (b : rhi::available()) if (b == rhi::Backend.NONE) none = true;
	assert(none);
	rhi::Device device = rhi::open(&&(rhi::DeviceDesc){ .backend = rhi::Backend.NONE })!!;
	defer device.close();
	rhi::NativeDevice native;
	assert(!device.native(&native));
}

fn void a_frame_goes_through_or_is_named() @test
{
	rhi::Device device = rhi::open(&&(rhi::DeviceDesc){ .backend = rhi::Backend.NONE })!!;
	defer device.close();
	assert(device.backend() == rhi::Backend.NONE);
	rhi::Surface window = device.create_surface(&&(rhi::SurfaceDesc){ .width = 64, .height = 32 })!!;
	assert(device.surface_size(window)!! == { 64, 32 });
	rhi::Shader shader = device.create_shader(&&(rhi::ShaderDesc){})!!;
	rhi::VertexAttribute position = { 0, rhi::VertexFormat.FLOAT2, 0, 0 };
	rhi::VertexBufferLayout layout = { 8, rhi::VertexStep.PER_VERTEX };
	rhi::Pipeline pipeline = device.create_pipeline(&&(rhi::PipelineDesc){
		.shader = shader, .attributes = &position, .attribute_count = 1, .buffers = &layout, .buffer_count = 1,
		.color_formats[0] = rhi::Format.RGBA8_UNORM })!!;
	rhi::Buffer quad = device.create_buffer(&&(rhi::BufferDesc){ .kind = rhi::BufferKind.VERTEX, .size = 32 })!!;
	char[32] bytes;
	device.update_buffer(quad, 0, &bytes)!!;

	rhi::Texture target = device.create_texture(&&(rhi::TextureDesc){
		.width = 8, .height = 8, .format = rhi::Format.RGBA8_UNORM, .usage = rhi::Usage.RENDER_TARGET | rhi::Usage.SAMPLED })!!;
	assert(device.texture_info(target)!!.width == 8);

	rhi::PassDesc on_window = rhi::pass_to_surface(window);
	rhi::PassDesc on_target = rhi::pass_to_texture(target);
	rhi::Command[*] frame = {
		rhi::begin_pass(&on_window), rhi::set_pipeline(pipeline), rhi::set_viewport(rhi::viewport_of(64, 32)),
		rhi::set_vertex_buffer(0, quad), rhi::draw(4), rhi::end_pass(),
		rhi::begin_pass(&on_target), rhi::end_pass(),
	};
	device.begin();
	device.record(&frame);
	device.submit()!!;
	assert(device.diagnostics().str_view() == "");
	device.present(window)!!;

	// A draw with nothing bound, named.
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::begin_pass(&on_window), rhi::set_pipeline(pipeline), rhi::draw(4), rhi::end_pass() });
	assert(@catch(device.submit()) == rhi::INVALID_ARGUMENT);
	assert(device.diagnostics().str_view().contains("command 2"));

	// One at a time, too.
	device.begin();
	device.cmd_begin_pass(&on_target);
	device.cmd_end_pass();
	device.submit()!!;

	// Flushed: OK on a device that hands work over as it is submitted.
	device.flush()!!;

	// An upscale where the device has no upscaler, refused and named.
	assert(!(device.caps().features & rhi::Feature.UPSCALE));
	rhi::UpscaleDesc upscale = { .color = target, .depth = target, .motion = target, .output = target, .render_width = 8, .render_height = 8 };
	device.begin();
	device.record(&&(rhi::Command[*]){ rhi::upscale(&upscale) });
	assert(@catch(device.submit()) == rhi::UNSUPPORTED);
	assert(device.diagnostics().str_view().contains("no upscaler"));

	// Ray structures where the device builds none.
	assert(!(device.caps().features & (rhi::Feature.RAY_STRUCTURES | rhi::Feature.RAY_QUERIES)));
	rhi::RayRange range = { .index_count = 3 };
	assert(@catch(device.create_ray_mesh(&&(rhi::RayMeshDesc){ .ranges = &range, .range_count = 1, .vertex_count = 3 })) == rhi::UNSUPPORTED);
	assert(@catch(device.create_ray_scene(&&(rhi::RaySceneDesc){ .capacity = 1 })) == rhi::UNSUPPORTED);
	foreach (command : (rhi::Command[*]){ rhi::build_ray_mesh((rhi::RayMesh)0, quad, quad), rhi::compact_ray_mesh((rhi::RayMesh)0),
	                                      rhi::build_ray_scene((rhi::RayScene)0, quad, 0), rhi::set_ray_scene((rhi::RayScene)0) })
	{
		device.begin();
		device.record(&&(rhi::Command[*]){ command });
		assert(@catch(device.submit()) == rhi::UNSUPPORTED);
	}

	// A destroyed handle is found.
	device.destroy_buffer(quad);
	assert(@catch(device.update_buffer(quad, 0, &bytes)) == rhi::INVALID_HANDLE);
}

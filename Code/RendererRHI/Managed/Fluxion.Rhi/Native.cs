// SPDX-License-Identifier: MIT OR Apache-2.0
// The C ABI, one import a function. Plain DllImport: with runtime marshalling
// off every signature is blittable, bool is the core's one byte and a handle
// is its eight. The recording calls are short and never call back, so they
// skip the GC transition.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

[assembly: DisableRuntimeMarshalling]

namespace Fluxion.Rhi;

/// <summary>UTF-8 copies of strings, freed together when the call is done.</summary>
internal unsafe ref struct Utf8Arena
{
    private List<nint>? owned;

    private T* Alloc<T>(int count) where T : unmanaged
    {
        var p = (T*)NativeMemory.Alloc((nuint)count, (nuint)sizeof(T));
        (owned ??= []).Add((nint)p);
        return p;
    }

    /// <summary>null for null; ended with a 0.</summary>
    public byte* Add(string? s)
    {
        if (s is null) return null;
        int len = Encoding.UTF8.GetByteCount(s);
        byte* p = Alloc<byte>(len + 1);
        Encoding.UTF8.GetBytes(s, new Span<byte>(p, len));
        p[len] = 0;
        return p;
    }

    public byte** AddAll(string[] all)
    {
        if (all.Length == 0) return null;
        var p = (byte**)Alloc<nint>(all.Length);
        for (int i = 0; i < all.Length; i++) p[i] = Add(all[i]);
        return p;
    }

    public readonly void Dispose()
    {
        if (owned is null) return;
        foreach (var p in owned) NativeMemory.Free((void*)p);
    }
}

internal static unsafe class Native
{
    private const string Lib = "fluxion_rhi";

    internal static string Text(byte* p) => p == null ? "" : Marshal.PtrToStringUTF8((nint)p)!;

    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_abi_version();
    [DllImport(Lib, ExactSpelling = true)] internal static extern Backend* fx_rhi_available(nuint* count);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_vulkan_loader_available();
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_hlsl_precompile(void* cache, HlslOptimization optimization, byte* target, byte* source);

    [DllImport(Lib, ExactSpelling = true)] internal static extern FormatInfo* fx_rhi_format_describe(Format format);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_format_is_compressed(Format format);
    [DllImport(Lib, ExactSpelling = true)] internal static extern nuint fx_rhi_format_row_bytes(Format format, uint width);
    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_format_row_count(Format format, uint height);
    [DllImport(Lib, ExactSpelling = true)] internal static extern nuint fx_rhi_format_image_bytes(Format format, uint width, uint height);
    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_mip_extent(uint size, uint level);
    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_full_mip_count(uint width, uint height, uint depth);
    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_vertex_format_size(VertexFormat format);

    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_device_open(DeviceDesc* desc, void** out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_device_close(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern InfoNative fx_rhi_device_info(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Clip fx_rhi_device_clip(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Caps* fx_rhi_device_caps(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_device_memory(void* device, MemoryInfo* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_device_timings(void* device, Timings* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern byte* fx_rhi_device_diagnostics(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_vulkan_instance(void* device, nint* instance, nint* get_instance_proc_addr);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_device_native(void* device, NativeDevice* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern long fx_rhi_native_format(void* device, Format format);
    [DllImport(Lib, ExactSpelling = true)] internal static extern nint fx_rhi_texture_native(void* device, Texture texture);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_wrap_texture(void* device, OutsideTextureDesc* desc, Texture* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_shared_texture(void* device, TextureDesc* desc, Texture* out_, nint* handle);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_open_shared_texture(void* device, nint handle, TextureDesc* desc, Texture* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_shared_fence(void* device, SharedFence* out_, nint* handle);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_open_shared_fence(void* device, nint handle, SharedFence* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_shared_fence(void* device, SharedFence fence);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_signal_shared_fence(void* device, SharedFence fence, ulong value);
    [DllImport(Lib, ExactSpelling = true)] internal static extern ulong fx_rhi_shared_fence_value(void* device, SharedFence fence);

    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_buffer(void* device, BufferDesc* desc, GpuBuffer* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_buffer(void* device, GpuBuffer buffer);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_update_buffer(void* device, GpuBuffer buffer, nuint offset, void* bytes, nuint size);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_read_buffer(void* device, GpuBuffer buffer, nuint offset, void* out_, nuint size);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_read_buffer_later(void* device, GpuBuffer buffer, nuint offset, nuint size, Readback* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_take_readback(void* device, Readback readback, void* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_drop_readback(void* device, Readback readback);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_begin_buffer(void* device, BufferDesc* desc, void** out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_begin_texture(void* device, TextureDesc* desc, void** out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_make_store(void* work);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_finish_buffer(void* device, void* work, GpuBuffer* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_finish_texture(void* device, void* work, Texture* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_texture(void* device, TextureDesc* desc, Texture* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_texture(void* device, Texture texture);
    [DllImport(Lib, ExactSpelling = true)]
    internal static extern Result fx_rhi_write_texture(void* device, Texture texture, TextureRegion* region, void* bytes, nuint size, nuint row_pitch, nuint slice_pitch);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_read_texture(void* device, Texture texture, Subresource* sub, void* out_, nuint capacity);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_texture_info_of(void* device, Texture texture, TextureInfo* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_sampler(void* device, SamplerDesc* desc, Sampler* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_sampler(void* device, Sampler sampler);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_shader(void* device, ShaderDescNative* desc, Shader* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_shader(void* device, Shader shader);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_pipeline(void* device, PipelineDescNative* desc, Pipeline* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_begin_pipeline(void* device, PipelineDescNative* desc, void** out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_begin_compute_pipeline(void* device, ComputePipelineDescNative* desc, void** out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_make_pipeline(void* work);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_finish_pipeline(void* device, void* work, Pipeline* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_compute_pipeline(void* device, ComputePipelineDescNative* desc, Pipeline* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_pipeline(void* device, Pipeline pipeline);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_bindless(void* device, BindlessDescNative* desc, Bindless* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_bindless(void* device, Bindless table);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_bindless_texture(void* device, Bindless table, uint index, Texture texture);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_bindless_sampler(void* device, Bindless table, uint index, Sampler sampler);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_ray_mesh(void* device, RayMeshDescNative* desc, RayMesh* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_ray_mesh(void* device, RayMesh mesh);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_ray_scene(void* device, RaySceneDescNative* desc, RayScene* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_ray_scene(void* device, RayScene scene);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_ray_mesh_info_of(void* device, RayMesh mesh, RayInfo* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_ray_scene_info_of(void* device, RayScene scene, RayInfo* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_create_surface(void* device, SurfaceDesc* desc, Surface* out_);
    [DllImport(Lib, ExactSpelling = true)] internal static extern void fx_rhi_destroy_surface(void* device, Surface surface);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_resize_surface(void* device, Surface surface, uint width, uint height);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_surface_size(void* device, Surface surface, uint* width, uint* height);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_set_present_mode(void* device, Surface surface, PresentMode mode);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_present(void* device, Surface surface);
    [DllImport(Lib, ExactSpelling = true)] internal static extern uint fx_rhi_surface_color_spaces(void* device, Surface surface);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_set_color_space(void* device, Surface surface, ColorSpace space);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Format fx_rhi_surface_format(void* device, Surface surface);

    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_begin(void* device);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_record(void* device, Command* commands, nuint count);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_submit(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_submit_to(void* device, Queue queue, Fence wait, Fence* done);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_fence_reached(void* device, Fence fence);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_wait_fence(void* device, Fence fence);
    [DllImport(Lib, ExactSpelling = true)] internal static extern WorkPoint fx_rhi_point_now(void* device);
    [DllImport(Lib, ExactSpelling = true)] internal static extern bool fx_rhi_point_passed(void* device, WorkPoint point);
    [DllImport(Lib, ExactSpelling = true)] internal static extern Result fx_rhi_flush(void* device);

    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_begin_pass(void* device, PassDesc* pass);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_end_pass(void* device);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_pipeline(void* device, Pipeline pipeline);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_viewport(void* device, Viewport viewport);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_scissor(void* device, Rect* rect);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_vertex_buffer(void* device, uint slot, GpuBuffer buffer, uint offset);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_index_buffer(void* device, GpuBuffer buffer, IndexFormat format);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_set_uniform_buffer(void* device, uint slot, GpuBuffer buffer, uint offset, uint size);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_texture(void* device, uint slot, Texture texture, Sampler sampler);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_draw(void* device, uint vertex_count, uint instance_count, uint first_vertex);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_draw_indexed(void* device, uint index_count, uint instance_count, uint first_index, int base_vertex);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_generate_mips(void* device, Texture texture);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_timestamp(void* device, uint mark);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_name(void* device, byte* name);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_set_storage_buffer(void* device, uint slot, GpuBuffer buffer, uint offset, uint size);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_storage_texture(void* device, uint slot, Texture texture, uint mip);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_bindless(void* device, Bindless table);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_dispatch(void* device, uint x, uint y, uint z);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_dispatch_indirect(void* device, GpuBuffer buffer, uint offset);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_draw_indirect(void* device, GpuBuffer buffer, uint offset, uint draw_count, uint stride, GpuBuffer count_buffer, uint count_offset);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_draw_indexed_indirect(void* device, GpuBuffer buffer, uint offset, uint draw_count, uint stride, GpuBuffer count_buffer, uint count_offset);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_draw_mesh(void* device, uint x, uint y, uint z);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_draw_mesh_indirect(void* device, GpuBuffer buffer, uint offset, uint draw_count, uint stride, GpuBuffer count_buffer, uint count_offset);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_barrier_buffer(void* device, GpuBuffer buffer, Access after);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_barrier_texture(void* device, Texture texture, Access after);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_barrier_all(void* device);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_build_ray_mesh(void* device, RayMesh mesh, GpuBuffer vertices, uint vertex_offset, GpuBuffer indices, uint index_offset, RayBuild how);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_compact_ray_mesh(void* device, RayMesh mesh);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition]
    internal static extern void fx_rhi_cmd_build_ray_scene(void* device, RayScene scene, GpuBuffer instances, uint offset, uint count);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_set_ray_scene(void* device, RayScene scene);
    [DllImport(Lib, ExactSpelling = true), SuppressGCTransition] internal static extern void fx_rhi_cmd_upscale(void* device, UpscaleDesc* desc);
}

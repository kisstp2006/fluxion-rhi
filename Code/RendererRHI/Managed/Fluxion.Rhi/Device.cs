// SPDX-License-Identifier: BSL-1.0
// A device: what it is and can do, its resources, and its frames. A frame is
// best a CommandList submitted in one call; the Cmd methods are for a few.
// Used from the thread that opened it.
namespace Fluxion.Rhi;

public readonly record struct DeviceInfo(Backend Backend, string Renderer, string Name);

public sealed unsafe class Device : IDisposable
{
    private void* handle;

    private Device(void* handle)
    {
        this.handle = handle;
        InfoNative info = Native.fx_rhi_device_info(handle);
        Info = new DeviceInfo(info.Backend, Native.Text(info.Renderer), Native.Text(info.Name));
    }

    public static Device Open(DeviceDesc desc)
    {
        void* handle;
        Result r = Native.fx_rhi_device_open(&desc, &handle);
        if (r != Result.Ok) throw new RhiException(r, "");
        return new Device(handle);
    }

    public static Device Open(Backend backend = Backend.Auto) => Open(new DeviceDesc { Backend = backend });

    /// <summary>Destroys everything still alive on it, then the device.</summary>
    public void Dispose()
    {
        if (handle != null) Native.fx_rhi_device_close(handle);
        handle = null;
    }

    private void* Live => handle != null ? handle : throw new ObjectDisposedException(nameof(Device));

    private void Check(Result r)
    {
        if (r != Result.Ok) throw new RhiException(r, Diagnostics);
    }

    public DeviceInfo Info { get; }
    public Backend Backend => Info.Backend;
    public Clip Clip => Native.fx_rhi_device_clip(Live);
    public ref readonly Caps Caps => ref *Native.fx_rhi_device_caps(Live);
    /// <summary>The last shader log or refusal, "" when nothing went wrong.</summary>
    public string Diagnostics => Native.Text(Native.fx_rhi_device_diagnostics(Live));

    /// <summary>How full the card is, where the driver says.</summary>
    public bool TryGetMemory(out MemoryInfo memory)
    {
        fixed (MemoryInfo* p = &memory) return Native.fx_rhi_device_memory(Live, p);
    }

    /// <summary>The marks of the newest finished frame, never waiting.</summary>
    public bool TryGetTimings(out Timings timings)
    {
        fixed (Timings* p = &timings) return Native.fx_rhi_device_timings(Live, p);
    }

    /// <summary>A Vulkan device's VkInstance and vkGetInstanceProcAddr, to make a VkSurfaceKHR with.</summary>
    public bool VulkanInstance(out nint instance, out nint getInstanceProcAddr)
    {
        fixed (nint* i = &instance, g = &getInstanceProcAddr) return Native.fx_rhi_vulkan_instance(Live, i, g);
    }

    // --- Buffers -------------------------------------------------------------

    /// <summary>size zero: as big as data.</summary>
    public GpuBuffer CreateBuffer<T>(BufferKind kind, ReadOnlySpan<T> data, bool dynamic = false, nuint size = 0, string? label = null) where T : unmanaged
    {
        using var arena = new Utf8Arena();
        nuint bytes = (nuint)(data.Length * sizeof(T));
        fixed (T* p = data)
        {
            var desc = new BufferDesc { Kind = kind, Dynamic = dynamic, Size = size != 0 ? size : bytes, Data = p, DataSize = bytes, Label = arena.Add(label) };
            GpuBuffer out_;
            Check(Native.fx_rhi_create_buffer(Live, &desc, &out_));
            return out_;
        }
    }

    public GpuBuffer CreateBuffer(BufferKind kind, nuint size, bool dynamic = false, string? label = null) =>
        CreateBuffer<byte>(kind, default, dynamic, size, label);

    public void UpdateBuffer<T>(GpuBuffer buffer, nuint offset, ReadOnlySpan<T> data) where T : unmanaged
    {
        fixed (T* p = data) Check(Native.fx_rhi_update_buffer(Live, buffer, offset, p, (nuint)(data.Length * sizeof(T))));
    }

    public void Destroy(GpuBuffer buffer) => Native.fx_rhi_destroy_buffer(Live, buffer);

    // --- Textures ------------------------------------------------------------

    /// <summary>data: level zero of every layer, face or slice, top row first.</summary>
    public Texture CreateTexture(TextureDesc desc, ReadOnlySpan<byte> data = default, string? label = null)
    {
        using var arena = new Utf8Arena();
        fixed (byte* p = data)
        {
            desc.Data = p;
            desc.DataSize = (nuint)data.Length;
            desc.Label = arena.Add(label);
            Texture out_;
            Check(Native.fx_rhi_create_texture(Live, &desc, &out_));
            return out_;
        }
    }

    /// <summary>A box of one level (null: all of level zero, every layer); rows top first, zero pitch tight.</summary>
    public void WriteTexture(Texture texture, ReadOnlySpan<byte> bytes, TextureRegion? region = null, nuint rowPitch = 0, nuint slicePitch = 0)
    {
        TextureRegion r = region.GetValueOrDefault();
        fixed (byte* p = bytes)
            Check(Native.fx_rhi_write_texture(Live, texture, region.HasValue ? &r : null, p, (nuint)bytes.Length, rowPitch, slicePitch));
    }

    /// <summary>One image (null: level zero, layer zero) as RGBA8, top row first, tight.</summary>
    public void ReadTexture(Texture texture, Span<byte> into, Subresource? sub = null)
    {
        Subresource s = sub.GetValueOrDefault();
        fixed (byte* p = into) Check(Native.fx_rhi_read_texture(Live, texture, sub.HasValue ? &s : null, p, (nuint)into.Length));
    }

    public TextureInfo InfoOf(Texture texture)
    {
        TextureInfo info;
        Check(Native.fx_rhi_texture_info_of(Live, texture, &info));
        return info;
    }

    public void Destroy(Texture texture) => Native.fx_rhi_destroy_texture(Live, texture);

    // --- Samplers, shaders and pipelines -------------------------------------

    public Sampler CreateSampler(SamplerDesc desc)
    {
        Sampler out_;
        Check(Native.fx_rhi_create_sampler(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Sampler sampler) => Native.fx_rhi_destroy_sampler(Live, sampler);

    /// <summary>Compiles and links; on failure the driver's log is in the exception.</summary>
    public Shader CreateShader(ShaderSources sources)
    {
        using var arena = new Utf8Arena();
        fixed (uint* sv = sources.SpirvVertex, sf = sources.SpirvFragment)
        {
            var desc = new ShaderDescNative
            {
                Glsl = new() { Vertex = arena.Add(sources.GlslVertex), Fragment = arena.Add(sources.GlslFragment) },
                GlslEs = new() { Vertex = arena.Add(sources.GlslEsVertex), Fragment = arena.Add(sources.GlslEsFragment) },
                Hlsl = new() { Vertex = arena.Add(sources.HlslVertex), Fragment = arena.Add(sources.HlslFragment) },
                Spirv = new()
                {
                    Vertex = sv, VertexCount = (nuint)(sources.SpirvVertex?.Length ?? 0),
                    Fragment = sf, FragmentCount = (nuint)(sources.SpirvFragment?.Length ?? 0),
                },
                Label = arena.Add(sources.Label),
            };
            Shader out_;
            Check(Native.fx_rhi_create_shader(Live, &desc, &out_));
            return out_;
        }
    }

    public void Destroy(Shader shader) => Native.fx_rhi_destroy_shader(Live, shader);

    public Pipeline CreatePipeline(PipelineSetup setup)
    {
        if (setup.ColorFormats.Length > Rhi.MaxColorAttachments) throw new ArgumentException("more colour formats than attachments", nameof(setup));
        using var arena = new Utf8Arena();
        fixed (VertexAttribute* attributes = setup.Attributes)
        fixed (VertexBufferLayout* buffers = setup.Buffers)
        {
            var desc = new PipelineDescNative
            {
                Shader = setup.Shader,
                Attributes = attributes, AttributeCount = (uint)setup.Attributes.Length,
                Buffers = buffers, BufferCount = (uint)setup.Buffers.Length,
                Topology = setup.Topology, Blend = setup.Blend, Depth = setup.Depth, Cull = setup.Cull, FrontFace = setup.FrontFace,
                UniformBlocks = arena.AddAll(setup.UniformBlocks), UniformBlockCount = (uint)setup.UniformBlocks.Length,
                Textures = arena.AddAll(setup.Textures), TextureCount = (uint)setup.Textures.Length,
                DepthFormat = setup.DepthFormat, Samples = setup.Samples, Label = arena.Add(setup.Label),
            };
            setup.ColorFormats.CopyTo(desc.ColorFormats);
            Pipeline out_;
            Check(Native.fx_rhi_create_pipeline(Live, &desc, &out_));
            return out_;
        }
    }

    public void Destroy(Pipeline pipeline) => Native.fx_rhi_destroy_pipeline(Live, pipeline);

    // --- Surfaces ------------------------------------------------------------

    public Surface CreateSurface(SurfaceDesc desc)
    {
        Surface out_;
        Check(Native.fx_rhi_create_surface(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Surface surface) => Native.fx_rhi_destroy_surface(Live, surface);
    /// <summary>The window changed size; nothing may be drawing. Zero (minimised) is ignored.</summary>
    public void Resize(Surface surface, uint width, uint height) => Check(Native.fx_rhi_resize_surface(Live, surface, width, height));

    public (uint Width, uint Height) SizeOf(Surface surface)
    {
        uint w, h;
        Check(Native.fx_rhi_surface_size(Live, surface, &w, &h));
        return (w, h);
    }

    public void SetPresentMode(Surface surface, PresentMode mode) => Check(Native.fx_rhi_set_present_mode(Live, surface, mode));
    public void Present(Surface surface) => Check(Native.fx_rhi_present(Live, surface));

    // --- Frames --------------------------------------------------------------

    /// <summary>Starts a frame's list, emptying the last.</summary>
    public void Begin() => Native.fx_rhi_begin(Live);
    public void Record(CommandList list) => list.RecordInto(Live);

    /// <summary>Commands made by hand; a BeginPass's Pass must point at memory that stays put for the call.</summary>
    public void Record(ReadOnlySpan<Command> commands)
    {
        fixed (Command* p = commands) Native.fx_rhi_record(Live, p, (nuint)commands.Length);
    }

    /// <summary>Checks the list, hands it to the backend and empties it, refused or not.</summary>
    public void Submit() => Check(Native.fx_rhi_submit(Live));

    /// <summary>A whole frame: begin, record the list, submit.</summary>
    public void Submit(CommandList list)
    {
        void* device = Live;
        Native.fx_rhi_begin(device);
        list.RecordInto(device);
        Check(Native.fx_rhi_submit(device));
    }

    public void CmdBeginPass(in PassDesc pass)
    {
        fixed (PassDesc* p = &pass) Native.fx_rhi_cmd_begin_pass(Live, p);
    }

    public void CmdEndPass() => Native.fx_rhi_cmd_end_pass(Live);
    public void CmdSetPipeline(Pipeline pipeline) => Native.fx_rhi_cmd_set_pipeline(Live, pipeline);
    public void CmdSetViewport(Viewport viewport) => Native.fx_rhi_cmd_set_viewport(Live, viewport);
    /// <summary>null: no scissor.</summary>
    public void CmdSetScissor(Rect? rect)
    {
        Rect r = rect.GetValueOrDefault();
        Native.fx_rhi_cmd_set_scissor(Live, rect.HasValue ? &r : null);
    }
    public void CmdSetVertexBuffer(uint slot, GpuBuffer buffer, uint offset = 0) => Native.fx_rhi_cmd_set_vertex_buffer(Live, slot, buffer, offset);
    public void CmdSetIndexBuffer(GpuBuffer buffer, IndexFormat format = IndexFormat.U16) => Native.fx_rhi_cmd_set_index_buffer(Live, buffer, format);
    public void CmdSetUniformBuffer(uint slot, GpuBuffer buffer, uint offset = 0, uint size = 0) => Native.fx_rhi_cmd_set_uniform_buffer(Live, slot, buffer, offset, size);
    public void CmdSetTexture(uint slot, Texture texture, Sampler sampler) => Native.fx_rhi_cmd_set_texture(Live, slot, texture, sampler);
    public void CmdDraw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0) => Native.fx_rhi_cmd_draw(Live, vertexCount, instanceCount, firstVertex);
    public void CmdDrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0) =>
        Native.fx_rhi_cmd_draw_indexed(Live, indexCount, instanceCount, firstIndex, baseVertex);
    public void CmdGenerateMips(Texture texture) => Native.fx_rhi_cmd_generate_mips(Live, texture);
    public void CmdTimestamp(uint mark) => Native.fx_rhi_cmd_timestamp(Live, mark);
}

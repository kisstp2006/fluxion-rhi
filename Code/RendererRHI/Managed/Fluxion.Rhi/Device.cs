// SPDX-License-Identifier: MIT OR Apache-2.0
// A device: what it is and can do, its resources, and its frames. A frame is
// best a CommandList submitted in one call; the Cmd methods are for a few.
// Used from the thread that opened it.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Interop = Fluxion.Rhi.Native;

namespace Fluxion.Rhi;

public readonly record struct DeviceInfo(Backend Backend, string Renderer, string Name);

public sealed unsafe class Device : IDisposable
{
    private void* handle;
    private readonly HlslOptimization hlslOptimization;
    private GCHandle teller; // the action told, kept while the core may call it

    private Device(void* handle, nint shaderCache, HlslOptimization hlslOptimization, GCHandle teller)
    {
        this.handle = handle;
        this.teller = teller;
        ShaderCache = shaderCache;
        this.hlslOptimization = hlslOptimization;
        InfoNative info = Interop.fx_rhi_device_info(handle);
        Info = new DeviceInfo(info.Backend, Interop.Text(info.Renderer), Interop.Text(info.Name));
    }

    /// <param name="tell">Told, in a sentence for a log, what a program cannot see while a call of the device's does not
    /// come back: that the graphics card has got nothing done for ten seconds, with what it was at where that is known,
    /// and after a minute that the device was given up, from when on submits, presents, flushes and waits say
    /// <see cref="Result.DeviceLost"/>, and so does whatever else fails. Something done is a named part, a pass or a
    /// submit begun or ended on Direct3D 12, and all that was handed over at once on Vulkan: work that takes the card
    /// longer than that minute is split. Called on the thread that waits, which may not use the device from there; what
    /// it throws goes nowhere. On Direct3D 12 and Vulkan, and the first of the two on Direct3D 11.</param>
    public static Device Open(DeviceDesc desc, Action<string>? tell = null)
    {
        GCHandle action = tell is null ? default : GCHandle.Alloc(tell);
        TellerNative teller = new() { Context = (void*)GCHandle.ToIntPtr(action), Tell = &Tell };
        if (tell is not null) desc.Teller = (nint)(&teller);
        void* handle;
        Result r = Interop.fx_rhi_device_open(&desc, &handle);
        if (r == Result.Ok) return new Device(handle, desc.ShaderCache, desc.HlslOptimization, action);
        if (action.IsAllocated) action.Free();
        throw new RhiException(r, "");
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void Tell(void* context, byte* sentence)
    {
        try { ((Action<string>)GCHandle.FromIntPtr((nint)context).Target!)(Interop.Text(sentence)); }
        catch { } // the core's frames are between here and whoever could catch it
    }

    /// <summary>An HLSL stage compiled ahead into the shader cache this device was opened with, as the device would
    /// compile it: see <see cref="Rhi.PrecompileHlsl"/>. Unlike the rest of a device it may be called from any thread,
    /// as it uses only the cache and the options it was opened with; Unsupported where it was given no cache.</summary>
    public Result PrecompileHlsl(string target, string source, HlslOptimization optimization = HlslOptimization.Full) =>
        ShaderCache == 0 ? Result.Unsupported
            : Rhi.PrecompileHlsl(ShaderCache, target, source, hlslOptimization == HlslOptimization.FastCompile ? hlslOptimization : optimization);

    /// <summary>The fx_rhi_shader_cache* the device was opened with (<see cref="DeviceDesc.ShaderCache"/>), 0 for none:
    /// for what compiles shaders for it, such as a DXIL compiler, to keep them in the same place.</summary>
    public nint ShaderCache { get; }

    public static Device Open(Backend backend = Backend.Auto) => Open(new DeviceDesc { Backend = backend });

    /// <summary>Destroys everything still alive on it, then the device.</summary>
    public void Dispose()
    {
        if (handle != null) Interop.fx_rhi_device_close(handle);
        handle = null;
        if (teller.IsAllocated) teller.Free(); // closing waits too, and may tell
    }

    private void* Live => handle != null ? handle : throw new ObjectDisposedException(nameof(Device));

    /// <param name="making">What was being made, for the message to name it.</param>
    private void Check(Result r, string? making = null)
    {
        if (r != Result.Ok) throw new RhiException(r, making is null ? Diagnostics : $"{Diagnostics} (making {making})");
    }

    public DeviceInfo Info { get; }
    public Backend Backend => Info.Backend;
    public Clip Clip => Interop.fx_rhi_device_clip(Live);
    public ref readonly Caps Caps => ref *Interop.fx_rhi_device_caps(Live);
    /// <summary>Why the card stopped, once it has, where the backend can tell; else the last shader log or refusal, "" when nothing went wrong.</summary>
    public string Diagnostics => Interop.Text(Interop.fx_rhi_device_diagnostics(Live));

    /// <summary>How full the card is, where the driver says.</summary>
    public bool TryGetMemory(out MemoryInfo memory)
    {
        fixed (MemoryInfo* p = &memory) return Interop.fx_rhi_device_memory(Live, p);
    }

    /// <summary>What the textures and buffers made here and not destroyed yet take, by who holds them. Pictures wrapped from outside and
    /// ray structures are not in it.</summary>
    public HeldMemory Held { get; } = new();

    /// <summary>The marks of the newest finished frame, never waiting.</summary>
    public bool TryGetTimings(out Timings timings)
    {
        fixed (Timings* p = &timings) return Interop.fx_rhi_device_timings(Live, p);
    }

    /// <summary>A Vulkan device's VkInstance and vkGetInstanceProcAddr, to make a VkSurfaceKHR with.</summary>
    public bool VulkanInstance(out nint instance, out nint getInstanceProcAddr)
    {
        fixed (nint* i = &instance, g = &getInstanceProcAddr) return Interop.fx_rhi_vulkan_instance(Live, i, g);
    }

    /// <summary>The device's own handles; null on NONE, GL, GLES and WebGL, which have none.</summary>
    public NativeDevice? Native
    {
        get
        {
            NativeDevice native;
            return Interop.fx_rhi_device_native(Live, &native) ? native : null;
        }
    }

    /// <summary>What the API calls a format: a DXGI_FORMAT (the typed one) or a VkFormat; 0 where there is none.</summary>
    public long NativeFormat(Format format) => Interop.fx_rhi_native_format(Live, format);

    /// <summary>The texture's own image: an ID3D11Texture2D* or 3D, an ID3D12Resource* or a VkImage; 0 where there is none.</summary>
    public nint NativeOf(Texture texture) => Interop.fx_rhi_texture_native(Live, texture);

    // --- Buffers -------------------------------------------------------------

    /// <summary>size zero: as big as data.</summary>
    public GpuBuffer CreateBuffer<T>(BufferKind kind, ReadOnlySpan<T> data, bool dynamic = false, nuint size = 0, string? label = null,
                                     BufferUsage usage = BufferUsage.None) where T : unmanaged
    {
        using var arena = new Utf8Arena();
        nuint bytes = (nuint)(data.Length * sizeof(T));
        fixed (T* p = data)
        {
            var desc = new BufferDesc
            {
                Kind = kind, Usage = usage, Dynamic = dynamic, Size = size != 0 ? size : bytes, Data = p, DataSize = bytes, Label = arena.Add(label),
            };
            GpuBuffer out_;
            Check(Interop.fx_rhi_create_buffer(Live, &desc, &out_));
            Held.Add(out_, desc.Size, label);
            return out_;
        }
    }

    public GpuBuffer CreateBuffer(BufferKind kind, nuint size, bool dynamic = false, string? label = null, BufferUsage usage = BufferUsage.None) =>
        CreateBuffer<byte>(kind, default, dynamic, size, label, usage);

    /// <summary>A buffer made on another thread while this one goes on, for one so large that the driver takes long over its memory;
    /// <see cref="BufferInMaking.Finish"/> gives it. Where only the device's own thread makes them, on OpenGL, it is made as it is
    /// finished.</summary>
    /// <param name="scheduler">Whose threads make it; the thread pool's with none.</param>
    public BufferInMaking BeginBuffer(BufferKind kind, nuint size, bool dynamic = false, string? label = null, BufferUsage usage = BufferUsage.None,
                                      TaskScheduler? scheduler = null)
    {
        var desc = new BufferDesc { Kind = kind, Usage = usage, Dynamic = dynamic, Size = size };
        void* work;
        Check(Interop.fx_rhi_begin_buffer(Live, &desc, &work));
        return new BufferInMaking(this, (nint)work, size, label, scheduler ?? TaskScheduler.Default);
    }

    internal GpuBuffer FinishBuffer(nint work, nuint size, string? label)
    {
        GpuBuffer made;
        Check(Interop.fx_rhi_finish_buffer(Live, (void*)work, &made));
        Held.Add(made, size, label);
        return made;
    }

    public void UpdateBuffer<T>(GpuBuffer buffer, nuint offset, ReadOnlySpan<T> data) where T : unmanaged
    {
        fixed (T* p = data) Check(Interop.fx_rhi_update_buffer(Live, buffer, offset, p, (nuint)(data.Length * sizeof(T))));
    }

    /// <summary>What the GPU left in a buffer, once everything submitted is done.</summary>
    public void ReadBuffer<T>(GpuBuffer buffer, nuint offset, Span<T> into) where T : unmanaged
    {
        fixed (T* p = into) Check(Interop.fx_rhi_read_buffer(Live, buffer, offset, p, (nuint)(into.Length * sizeof(T))));
    }

    /// <summary>The same bytes without waiting for them: copied behind everything submitted so far, to take with
    /// <see cref="TryTake{T}"/> once the GPU is past it. A device that cannot copy behind its work reads them at once.</summary>
    public Readback ReadBufferLater(GpuBuffer buffer, nuint offset, nuint size)
    {
        Readback readback;
        Check(Interop.fx_rhi_read_buffer_later(Live, buffer, offset, size, &readback));
        return readback;
    }

    /// <summary>The bytes of a readback once the GPU has copied them, never waiting: false until then; true with them in
    /// <paramref name="into"/>, which must hold as many as were asked, and the readback gone.</summary>
    public bool TryTake<T>(Readback readback, Span<T> into) where T : unmanaged
    {
        fixed (T* p = into) return Interop.fx_rhi_take_readback(Live, readback, p);
    }

    /// <summary>A readback not wanted any more.</summary>
    public void Drop(Readback readback) => Interop.fx_rhi_drop_readback(Live, readback);

    public void Destroy(GpuBuffer buffer)
    {
        Interop.fx_rhi_destroy_buffer(Live, buffer);
        Held.Remove(buffer);
    }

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
            Check(Interop.fx_rhi_create_texture(Live, &desc, &out_));
            Held.Add(out_, desc, label);
            return out_;
        }
    }

    /// <summary>A texture made on another thread while this one goes on, for one so large that the driver takes long over its memory;
    /// <see cref="TextureInMaking.Finish"/> gives it, with what its memory happens to hold but on Direct3D 12, which begins it at nought.
    /// Where only the device's own thread makes them, on OpenGL, it is made as it is finished.</summary>
    /// <param name="scheduler">Whose threads make it; the thread pool's with none.</param>
    public TextureInMaking BeginTexture(TextureDesc desc, string? label = null, TaskScheduler? scheduler = null)
    {
        void* work;
        Check(Interop.fx_rhi_begin_texture(Live, &desc, &work));
        return new TextureInMaking(this, (nint)work, desc, label, scheduler ?? TaskScheduler.Default);
    }

    internal Texture FinishTexture(nint work, in TextureDesc desc, string? label)
    {
        Texture made;
        Check(Interop.fx_rhi_finish_texture(Live, (void*)work, &made));
        Held.Add(made, desc, label);
        return made;
    }

    /// <summary>A box of one level (null: all of level zero, every layer); rows top first, zero pitch tight.</summary>
    public void WriteTexture(Texture texture, ReadOnlySpan<byte> bytes, TextureRegion? region = null, nuint rowPitch = 0, nuint slicePitch = 0)
    {
        TextureRegion r = region.GetValueOrDefault();
        fixed (byte* p = bytes)
            Check(Interop.fx_rhi_write_texture(Live, texture, region.HasValue ? &r : null, p, (nuint)bytes.Length, rowPitch, slicePitch));
    }

    /// <summary>One image (null: level zero, layer zero) as RGBA8, top row first, tight.</summary>
    public void ReadTexture(Texture texture, Span<byte> into, Subresource? sub = null)
    {
        Subresource s = sub.GetValueOrDefault();
        fixed (byte* p = into) Check(Interop.fx_rhi_read_texture(Live, texture, sub.HasValue ? &s : null, p, (nuint)into.Length));
    }

    public TextureInfo InfoOf(Texture texture)
    {
        TextureInfo info;
        Check(Interop.fx_rhi_texture_info_of(Live, texture, &info));
        return info;
    }

    /// <summary>A texture over an image made outside the device, such as an XR runtime's swapchain image: drawn into
    /// and copied as the device's own, sampled only when it is handed back <see cref="OutsideState.Sampled"/>, and handed
    /// back after every submit in the state it came in. Destroying it, or the device, leaves the image, which its owner
    /// may destroy as soon as the destroy returns.</summary>
    public Texture Wrap(OutsideTextureDesc desc, string? label = null)
    {
        using var arena = new Utf8Arena();
        desc.Texture.Label = arena.Add(label);
        Texture out_;
        Check(Interop.fx_rhi_wrap_texture(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Texture texture)
    {
        Interop.fx_rhi_destroy_texture(Live, texture);
        Held.Remove(texture);
    }

    // --- Shared with another program ------------------------------------------

    /// <summary>A picture another program on the same card opens with <see cref="OpenShared"/>, nothing copied between the two; both
    /// say the same width, height and format. It is D2 with one level, drawn into, sampled or both, and holds no data.
    /// <see cref="SharedFence"/> says when the other has drawn: nothing else keeps the two off it at once. The handle is
    /// Windows', good in this program until it is given to the other by DuplicateHandle; the caller closes it.</summary>
    public Texture CreateShared(TextureDesc desc, out nint handle, string? label = null)
    {
        using var arena = new Utf8Arena();
        desc.Label = arena.Add(label);
        Texture out_;
        nint made;
        Check(Interop.fx_rhi_create_shared_texture(Live, &desc, &out_, &made));
        Held.Add(out_, desc, label);
        handle = made;
        return out_;
    }

    /// <summary>A picture another program made with <see cref="CreateShared"/>, by a handle good in this one. The handle may be closed
    /// as soon as it is opened. Open it before it is drawn into: opening may lose what it held.</summary>
    public Texture OpenShared(nint handle, TextureDesc desc, string? label = null)
    {
        using var arena = new Utf8Arena();
        desc.Label = arena.Add(label);
        Texture out_;
        Check(Interop.fx_rhi_open_shared_texture(Live, handle, &desc, &out_));
        return out_;
    }

    /// <summary>A number that grows from zero, which another program sees too, by a handle as <see cref="CreateShared"/> gives.</summary>
    public SharedFence CreateSharedFence(out nint handle)
    {
        SharedFence out_;
        nint made;
        Check(Interop.fx_rhi_create_shared_fence(Live, &out_, &made));
        handle = made;
        return out_;
    }

    /// <summary>And one for this device alone, which tells how far its own work is.</summary>
    public SharedFence CreateSharedFence()
    {
        SharedFence out_;
        Check(Interop.fx_rhi_create_shared_fence(Live, &out_, null));
        return out_;
    }

    public SharedFence OpenSharedFence(nint handle)
    {
        SharedFence out_;
        Check(Interop.fx_rhi_open_shared_fence(Live, handle, &out_));
        return out_;
    }

    public void Destroy(SharedFence fence) => Interop.fx_rhi_destroy_shared_fence(Live, fence);

    /// <summary>Hands everything submitted so far to the queue and lets the fence reach value once the card has done it: a value
    /// larger than the last.</summary>
    public void Signal(SharedFence fence, ulong value) => Check(Interop.fx_rhi_signal_shared_fence(Live, fence, value));

    /// <summary>What the fence has reached, never waiting; <see cref="ulong.MaxValue"/> once either program's device has stopped,
    /// whose work is then not done, whatever it said.</summary>
    public ulong ValueOf(SharedFence fence) => Interop.fx_rhi_shared_fence_value(Live, fence);

    // --- Samplers, shaders and pipelines -------------------------------------

    public Sampler CreateSampler(SamplerDesc desc)
    {
        Sampler out_;
        Check(Interop.fx_rhi_create_sampler(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Sampler sampler) => Interop.fx_rhi_destroy_sampler(Live, sampler);

    /// <summary>Compiles and links; on failure the driver's log is in the exception.</summary>
    public Shader CreateShader(ShaderSources sources)
    {
        using var arena = new Utf8Arena();
        fixed (uint* sv = sources.SpirvVertex, sf = sources.SpirvFragment, sc = sources.SpirvCompute, st = sources.SpirvTask, sm = sources.SpirvMesh)
        fixed (byte* dv = sources.DxilVertex, df = sources.DxilFragment, dc = sources.DxilCompute, dt = sources.DxilTask, dm = sources.DxilMesh)
        {
            var desc = new ShaderDescNative
            {
                Glsl = new() { Vertex = arena.Add(sources.GlslVertex), Fragment = arena.Add(sources.GlslFragment) },
                GlslEs = new() { Vertex = arena.Add(sources.GlslEsVertex), Fragment = arena.Add(sources.GlslEsFragment) },
                Hlsl = new() { Vertex = arena.Add(sources.HlslVertex), Fragment = arena.Add(sources.HlslFragment), Compute = arena.Add(sources.HlslCompute) },
                Spirv = new()
                {
                    Vertex = sv, VertexCount = (nuint)(sources.SpirvVertex?.Length ?? 0),
                    Fragment = sf, FragmentCount = (nuint)(sources.SpirvFragment?.Length ?? 0),
                    Compute = sc, ComputeCount = (nuint)(sources.SpirvCompute?.Length ?? 0),
                    Task = st, TaskCount = (nuint)(sources.SpirvTask?.Length ?? 0),
                    Mesh = sm, MeshCount = (nuint)(sources.SpirvMesh?.Length ?? 0),
                },
                Dxil = new()
                {
                    Vertex = dv, VertexSize = (nuint)(sources.DxilVertex?.Length ?? 0),
                    Fragment = df, FragmentSize = (nuint)(sources.DxilFragment?.Length ?? 0),
                    Compute = dc, ComputeSize = (nuint)(sources.DxilCompute?.Length ?? 0),
                    Task = dt, TaskSize = (nuint)(sources.DxilTask?.Length ?? 0),
                    Mesh = dm, MeshSize = (nuint)(sources.DxilMesh?.Length ?? 0),
                },
                Label = arena.Add(sources.Label),
                HlslOptimization = sources.HlslOptimization,
            };
            Shader out_;
            Check(Interop.fx_rhi_create_shader(Live, &desc, &out_));
            return out_;
        }
    }

    public void Destroy(Shader shader) => Interop.fx_rhi_destroy_shader(Live, shader);

    public Pipeline CreatePipeline(PipelineSetup setup)
    {
        Pipeline made;
        Make(setup, &made, null);
        return made;
    }

    /// <summary>A pipeline made on another thread while this one goes on, for a shader the driver takes long over;
    /// <see cref="PipelineInMaking.Finish"/> gives it. Its shader stays until then. Where only the device's own thread makes
    /// pipelines, on Direct3D 11 and OpenGL, it is made before this returns.</summary>
    /// <param name="scheduler">Whose threads make it; the thread pool's with none.</param>
    public PipelineInMaking BeginPipeline(PipelineSetup setup, TaskScheduler? scheduler = null)
    {
        void* work;
        Make(setup, null, &work);
        return new PipelineInMaking(this, (nint)work, scheduler ?? TaskScheduler.Default);
    }

    internal Pipeline Finish(nint work)
    {
        Pipeline made;
        Check(Interop.fx_rhi_finish_pipeline(Live, (void*)work, &made));
        return made;
    }

    /// <summary>The pipeline, or where <paramref name="work"/> asks for that instead, the work of making it.</summary>
    private void Make(PipelineSetup setup, Pipeline* made, void** work)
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
            Check(work == null ? Interop.fx_rhi_create_pipeline(Live, &desc, made) : Interop.fx_rhi_begin_pipeline(Live, &desc, work), setup.Label);
        }
    }

    /// <summary>A pipeline that dispatches a shader's compute stage.</summary>
    public Pipeline CreateComputePipeline(Shader shader, string? label = null)
    {
        using var arena = new Utf8Arena();
        var desc = new ComputePipelineDescNative { Shader = shader, Label = arena.Add(label) };
        Pipeline out_;
        Check(Interop.fx_rhi_create_compute_pipeline(Live, &desc, &out_), label);
        return out_;
    }

    /// <summary>The same made on another thread, as <see cref="BeginPipeline"/> does: a program that needs a hundred of them has them after a fraction of the time.</summary>
    public PipelineInMaking BeginComputePipeline(Shader shader, string? label = null, TaskScheduler? scheduler = null)
    {
        var desc = new ComputePipelineDescNative { Shader = shader };
        void* work;
        Check(Interop.fx_rhi_begin_compute_pipeline(Live, &desc, &work), label);
        return new PipelineInMaking(this, (nint)work, scheduler ?? TaskScheduler.Default);
    }

    public void Destroy(Pipeline pipeline) => Interop.fx_rhi_destroy_pipeline(Live, pipeline);

    // --- Bindless tables -----------------------------------------------------

    /// <summary>Textures and samplers a shader picks by index; every index reads nothing until it is put.</summary>
    public Bindless CreateBindless(uint textures, uint samplers, string? label = null)
    {
        using var arena = new Utf8Arena();
        var desc = new BindlessDescNative { Textures = textures, Samplers = samplers, Label = arena.Add(label) };
        Bindless out_;
        Check(Interop.fx_rhi_create_bindless(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Bindless table) => Interop.fx_rhi_destroy_bindless(Live, table);
    /// <summary>A sampled texture (or none) at an index, outside any frame in flight that reads it.</summary>
    public void Put(Bindless table, uint index, Texture texture) => Check(Interop.fx_rhi_bindless_texture(Live, table, index, texture));
    public void Put(Bindless table, uint index, Sampler sampler) => Check(Interop.fx_rhi_bindless_sampler(Live, table, index, sampler));

    // --- Rays ----------------------------------------------------------------

    /// <summary>A ray mesh of these ranges' size, holding nothing until a list builds it from vertexCount positions,
    /// three floats each vertexStride bytes apart (zero: 12). One destroyed must be in no scene traced after.</summary>
    public RayMesh CreateRayMesh(ReadOnlySpan<RayRange> ranges, uint vertexCount, uint vertexStride = 0, IndexFormat indexFormat = IndexFormat.U16,
                                 RayFlags flags = RayFlags.None, string? label = null)
    {
        using var arena = new Utf8Arena();
        fixed (RayRange* r = ranges)
        {
            var desc = new RayMeshDescNative
            {
                Ranges = r, RangeCount = (uint)ranges.Length, VertexStride = vertexStride, VertexCount = vertexCount, IndexFormat = indexFormat, Flags = flags,
                Label = arena.Add(label),
            };
            RayMesh out_;
            Check(Interop.fx_rhi_create_ray_mesh(Live, &desc, &out_));
            return out_;
        }
    }

    /// <summary>A ray scene of up to capacity instances, holding nothing until a list builds it.</summary>
    public RayScene CreateRayScene(uint capacity, RayFlags flags = RayFlags.None, string? label = null)
    {
        using var arena = new Utf8Arena();
        var desc = new RaySceneDescNative { Capacity = capacity, Flags = flags, Label = arena.Add(label) };
        RayScene out_;
        Check(Interop.fx_rhi_create_ray_scene(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(RayMesh mesh) => Interop.fx_rhi_destroy_ray_mesh(Live, mesh);
    public void Destroy(RayScene scene) => Interop.fx_rhi_destroy_ray_scene(Live, scene);

    /// <summary>Where it is and its size, never waiting.</summary>
    public RayInfo InfoOf(RayMesh mesh)
    {
        RayInfo out_;
        Check(Interop.fx_rhi_ray_mesh_info_of(Live, mesh, &out_));
        return out_;
    }

    public RayInfo InfoOf(RayScene scene)
    {
        RayInfo out_;
        Check(Interop.fx_rhi_ray_scene_info_of(Live, scene, &out_));
        return out_;
    }

    // --- Surfaces ------------------------------------------------------------

    public Surface CreateSurface(SurfaceDesc desc)
    {
        Surface out_;
        Check(Interop.fx_rhi_create_surface(Live, &desc, &out_));
        return out_;
    }

    public void Destroy(Surface surface) => Interop.fx_rhi_destroy_surface(Live, surface);
    /// <summary>The window changed size; nothing may be drawing. Zero (minimised) is ignored.</summary>
    public void Resize(Surface surface, uint width, uint height) => Check(Interop.fx_rhi_resize_surface(Live, surface, width, height));

    public (uint Width, uint Height) SizeOf(Surface surface)
    {
        uint w, h;
        Check(Interop.fx_rhi_surface_size(Live, surface, &w, &h));
        return (w, h);
    }

    public void SetPresentMode(Surface surface, PresentMode mode) => Check(Interop.fx_rhi_set_present_mode(Live, surface, mode));
    public void Present(Surface surface) => Check(Interop.fx_rhi_present(Live, surface));

    /// <summary>A bit (1 &lt;&lt; <see cref="ColorSpace"/>) per colour space the surface's display takes now; sRGB always.</summary>
    public uint ColorSpacesOf(Surface surface) => Interop.fx_rhi_surface_color_spaces(Live, surface);
    /// <summary>Remakes the surface's buffers in that colour space; nothing may be drawing. Unsupported leaves it in sRGB.</summary>
    public void SetColorSpace(Surface surface, ColorSpace space) => Check(Interop.fx_rhi_set_color_space(Live, surface, space));
    /// <summary>The format a pass draws into the surface in, for its pipelines.</summary>
    public Format FormatOf(Surface surface) => Interop.fx_rhi_surface_format(Live, surface);

    // --- Frames --------------------------------------------------------------

    /// <summary>Starts a frame's list, emptying the last.</summary>
    public void Begin() => Interop.fx_rhi_begin(Live);
    public void Record(CommandList list) => list.RecordInto(Live);

    /// <summary>Commands made by hand; a BeginPass's Pass must point at memory that stays put for the call.</summary>
    public void Record(ReadOnlySpan<Command> commands)
    {
        fixed (Command* p = commands) Interop.fx_rhi_record(Live, p, (nuint)commands.Length);
    }

    /// <summary>Checks the list, hands it to the backend and empties it, refused or not.</summary>
    public void Submit() => Check(Interop.fx_rhi_submit(Live));

    /// <summary>The list to a queue, after the GPU reaches wait (none: at once); the fence of its end.</summary>
    public Fence SubmitTo(Queue queue, Fence wait = default)
    {
        Fence done;
        Check(Interop.fx_rhi_submit_to(Live, queue, wait, &done));
        return done;
    }

    /// <summary>A whole list to a queue: begin, record, submit after wait.</summary>
    public Fence SubmitTo(Queue queue, CommandList list, Fence wait = default)
    {
        void* device = Live;
        Interop.fx_rhi_begin(device);
        list.RecordInto(device);
        Fence done;
        Check(Interop.fx_rhi_submit_to(device, queue, wait, &done));
        return done;
    }

    /// <summary>Whether the GPU is past a fence, never waiting.</summary>
    public bool Reached(Fence fence) => Interop.fx_rhi_fence_reached(Live, fence);
    public void Wait(Fence fence) => Check(Interop.fx_rhi_wait_fence(Live, fence));

    /// <summary>How far the device was given work, on every queue: everything submitted before the call, handed to the
    /// GPU already or not. A number is all it is, so one may be taken for each thing that has to outlive what reads it:
    /// a place in a bindless table is another texture's once a point <see cref="HasPassed"/> that was taken after the
    /// last list that names it was submitted.</summary>
    public WorkPoint PointNow() => Interop.fx_rhi_point_now(Live);

    /// <summary>Whether the GPU is past a point, never waiting and handing nothing over (a present or <see cref="Flush"/>
    /// does). Always, on a backend whose driver itself keeps what is written over: Direct3D 11, OpenGL and WebGL.</summary>
    public bool HasPassed(WorkPoint point) => Interop.fx_rhi_point_passed(Live, point);

    /// <summary>Hands everything submitted so far to the GPU's queue now, without waiting and without a surface: what an
    /// XR runtime needs before a swapchain image goes back to it. The next submit starts afresh.</summary>
    public void Flush() => Check(Interop.fx_rhi_flush(Live));

    /// <summary>A whole frame: begin, record the list, submit.</summary>
    public void Submit(CommandList list)
    {
        void* device = Live;
        Interop.fx_rhi_begin(device);
        list.RecordInto(device);
        Check(Interop.fx_rhi_submit(device));
    }

    public void CmdBeginPass(in PassDesc pass)
    {
        fixed (PassDesc* p = &pass) Interop.fx_rhi_cmd_begin_pass(Live, p);
    }

    public void CmdEndPass() => Interop.fx_rhi_cmd_end_pass(Live);
    public void CmdSetPipeline(Pipeline pipeline) => Interop.fx_rhi_cmd_set_pipeline(Live, pipeline);
    public void CmdSetViewport(Viewport viewport) => Interop.fx_rhi_cmd_set_viewport(Live, viewport);
    /// <summary>null: no scissor.</summary>
    public void CmdSetScissor(Rect? rect)
    {
        Rect r = rect.GetValueOrDefault();
        Interop.fx_rhi_cmd_set_scissor(Live, rect.HasValue ? &r : null);
    }
    public void CmdSetVertexBuffer(uint slot, GpuBuffer buffer, uint offset = 0) => Interop.fx_rhi_cmd_set_vertex_buffer(Live, slot, buffer, offset);
    public void CmdSetIndexBuffer(GpuBuffer buffer, IndexFormat format = IndexFormat.U16) => Interop.fx_rhi_cmd_set_index_buffer(Live, buffer, format);
    public void CmdSetUniformBuffer(uint slot, GpuBuffer buffer, uint offset = 0, uint size = 0) => Interop.fx_rhi_cmd_set_uniform_buffer(Live, slot, buffer, offset, size);
    public void CmdSetTexture(uint slot, Texture texture, Sampler sampler) => Interop.fx_rhi_cmd_set_texture(Live, slot, texture, sampler);
    public void CmdDraw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0) => Interop.fx_rhi_cmd_draw(Live, vertexCount, instanceCount, firstVertex);
    public void CmdDrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0) =>
        Interop.fx_rhi_cmd_draw_indexed(Live, indexCount, instanceCount, firstIndex, baseVertex);
    public void CmdGenerateMips(Texture texture) => Interop.fx_rhi_cmd_generate_mips(Live, texture);
    public void CmdTimestamp(uint mark) => Interop.fx_rhi_cmd_timestamp(Live, mark);

    /// <summary><see cref="CommandList.Name"/>.</summary>
    public void CmdName(string name)
    {
        using var arena = new Utf8Arena();
        Interop.fx_rhi_cmd_name(Live, arena.Add(name));
    }

    public void CmdSetStorageBuffer(uint slot, GpuBuffer buffer, uint offset = 0, uint size = 0) => Interop.fx_rhi_cmd_set_storage_buffer(Live, slot, buffer, offset, size);
    public void CmdSetStorageTexture(uint slot, Texture texture, uint mip = 0) => Interop.fx_rhi_cmd_set_storage_texture(Live, slot, texture, mip);
    public void CmdSetBindless(Bindless table) => Interop.fx_rhi_cmd_set_bindless(Live, table);
    public void CmdDispatch(uint x, uint y = 1, uint z = 1) => Interop.fx_rhi_cmd_dispatch(Live, x, y, z);
    public void CmdDispatchIndirect(GpuBuffer buffer, uint offset = 0) => Interop.fx_rhi_cmd_dispatch_indirect(Live, buffer, offset);
    public void CmdDrawIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Interop.fx_rhi_cmd_draw_indirect(Live, buffer, offset, drawCount, stride, countBuffer, countOffset);
    public void CmdDrawIndexedIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Interop.fx_rhi_cmd_draw_indexed_indirect(Live, buffer, offset, drawCount, stride, countBuffer, countOffset);
    public void CmdDrawMesh(uint x, uint y = 1, uint z = 1) => Interop.fx_rhi_cmd_draw_mesh(Live, x, y, z);
    public void CmdDrawMeshIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Interop.fx_rhi_cmd_draw_mesh_indirect(Live, buffer, offset, drawCount, stride, countBuffer, countOffset);
    public void CmdBarrier(GpuBuffer buffer, Access after) => Interop.fx_rhi_cmd_barrier_buffer(Live, buffer, after);
    public void CmdBarrier(Texture texture, Access after) => Interop.fx_rhi_cmd_barrier_texture(Live, texture, after);
    public void CmdBarrierAll() => Interop.fx_rhi_cmd_barrier_all(Live);
    public void CmdBuildRayMesh(RayMesh mesh, GpuBuffer vertices, GpuBuffer indices, RayBuild how = RayBuild.Build, uint vertexOffset = 0, uint indexOffset = 0) =>
        Interop.fx_rhi_cmd_build_ray_mesh(Live, mesh, vertices, vertexOffset, indices, indexOffset, how);
    public void CmdCompactRayMesh(RayMesh mesh) => Interop.fx_rhi_cmd_compact_ray_mesh(Live, mesh);
    public void CmdBuildRayScene(RayScene scene, GpuBuffer instances, uint count, uint offset = 0) => Interop.fx_rhi_cmd_build_ray_scene(Live, scene, instances, offset, count);
    public void CmdSetRayScene(RayScene scene) => Interop.fx_rhi_cmd_set_ray_scene(Live, scene);

    public void CmdUpscale(in UpscaleDesc upscale)
    {
        fixed (UpscaleDesc* u = &upscale) Interop.fx_rhi_cmd_upscale(Live, u);
    }
}

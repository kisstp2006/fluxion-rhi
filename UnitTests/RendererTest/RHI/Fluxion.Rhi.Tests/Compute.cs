// SPDX-License-Identifier: MIT OR Apache-2.0
// The C# layer beyond drawing, on each Direct3D and Vulkan card this machine
// has: dispatches and storage, indirect and mesh draws, bindless tables, the
// compute queue, shading rates from a picture, the pipeline cache and HDR
// surfaces, each read back where the caps say the device has it and refused
// where they say it has not. The shaders are the files in
// Data/Base/Shaders/Tests, embedded.
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Fluxion.Rhi;

static unsafe partial class Program
{
    const uint Side = 64;              // the targets drawn into
    const uint Columns = 4;            // columns-mesh's, and the vertex columns', across Side
    const uint ColumnWidth = Side / Columns;
    const uint Group = 64;             // the threads of fill's and scale's workgroups
    const uint RampSide = 16;          // ramp's level, 8x8 groups of it
    const uint RampGroups = RampSide / 8;
    const uint Bias = 7;               // fill's uniform
    const byte White = 0xFF;
    const uint PopupWindow = 0x8000_0000;
    const uint KeepPlaceOrderAndFocus = 0x0002 | 0x0004 | 0x0010; // SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE

    static readonly byte[] pixels = new byte[Side * Side * 4];

    static byte[] Bytes(string file)
    {
        using Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(file) ?? throw new FileNotFoundException(file);
        var bytes = new byte[stream.Length];
        stream.ReadExactly(bytes);
        return bytes;
    }

    static string Hlsl(string name) => Encoding.UTF8.GetString(Bytes(name + ".hlsl"));
    static uint[] Spirv(string name) => MemoryMarshal.Cast<byte, uint>(Bytes(name + ".spv")).ToArray();
    static byte[] Dxil(string name) => Bytes(name + ".dxil");

    static bool Has(Device device, Features feature) => (device.Caps.Features & feature) != 0;

    static Pipeline ComputePipeline(Device device, string name)
    {
        Shader shader = device.CreateShader(new ShaderSources { HlslCompute = Hlsl(name), SpirvCompute = Spirv(name), Label = name });
        Pipeline pipeline = device.CreateComputePipeline(shader, name);
        device.Destroy(shader); // the pipeline keeps what it needs
        return pipeline;
    }

    /// <summary>One RGBA8 target; no vertex buffers, or with positions a float2 from slot 0.</summary>
    static Pipeline DrawPipeline(Device device, ShaderSources sources, bool positions = false)
    {
        Shader shader = device.CreateShader(sources);
        Pipeline pipeline = device.CreatePipeline(new PipelineSetup
        {
            Shader = shader,
            Attributes = positions ? [new VertexAttribute(0, VertexFormat.Float2)] : [],
            Buffers = positions ? [new VertexBufferLayout(8)] : [],
            ColorFormats = [Format.Rgba8Unorm],
        });
        device.Destroy(shader);
        return pipeline;
    }

    static GpuBuffer Storage(Device device, uint size, BufferUsage usage = BufferUsage.None) =>
        device.CreateBuffer(BufferKind.Storage, size, usage: usage);

    static GpuBuffer Storage<T>(Device device, ReadOnlySpan<T> data, BufferUsage usage = BufferUsage.None) where T : unmanaged =>
        device.CreateBuffer(BufferKind.Storage, data, usage: usage);

    static Texture Target(Device device) =>
        device.CreateTexture(new TextureDesc { Width = Side, Height = Side, Format = Format.Rgba8Unorm, Usage = Usage.RenderTarget | Usage.Sampled });

    static uint ReadWord(Device device, GpuBuffer buffer, uint offset = 0)
    {
        Span<uint> word = [0xDEAD_BEEF];
        device.ReadBuffer(buffer, offset, word);
        return word[0];
    }

    static ReadOnlySpan<byte> Pixel(uint x, uint y, uint width = Side) => pixels.AsSpan((int)((y * width + x) * 4), 4);

    /// <summary>A bit per column of the target drawn white, halfway down.</summary>
    static uint WhiteColumns(Device device, Texture texture)
    {
        device.ReadTexture(texture, pixels);
        uint bits = 0;
        for (uint column = 0; column < Columns; column++)
        {
            ReadOnlySpan<byte> at = Pixel(column * ColumnWidth + ColumnWidth / 2, Side / 2);
            if (at[0] == White && at[1] == White && at[2] == White) bits |= 1u << (int)column;
        }
        return bits;
    }

    // ---- Compute -------------------------------------------------------------

    /// <summary>Two groups store index * 3 + bias and count themselves with an atomic.</summary>
    static void ADispatchFillsABuffer(Device device, CommandList list)
    {
        const uint Groups = 2, Filled = Groups * Group;
        Pipeline fill = ComputePipeline(device, "fill");
        GpuBuffer values = Storage(device, Filled * 4), counter = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [Bias, 0, 0, 0]);
        list.Clear();
        list.Barrier(values, Access.Storage);
        list.Barrier(counter, Access.Storage);
        list.SetPipeline(fill);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, counter);
        list.Dispatch(Groups);
        list.Barrier(values, Access.Read);
        list.Barrier(counter, Access.Read);
        device.Submit(list);
        Readback later = device.ReadBufferLater(values, 0, Filled * 4), dropped = device.ReadBufferLater(values, 4, 4);
        Span<uint> got = stackalloc uint[(int)Filled];
        device.ReadBuffer(values, 0, got);
        bool right = true;
        for (int i = 0; i < got.Length; i++) right &= got[i] == i * 3 + Bias;
        Check(right && ReadWord(device, counter) == Filled, "a dispatch fills a buffer and counts with an atomic");

        // ReadBuffer waited for everything, so the copy made behind the dispatch is there to take, once.
        Span<uint> taken = stackalloc uint[(int)Filled];
        bool took = device.TryTake(later, taken);
        Check(took && taken.SequenceEqual(got) && !device.TryTake(later, taken), "a readback is taken once the GPU is past it");
        device.Drop(dropped);

        // A write to a buffer still in Read is refused, and so is a dispatch inside a pass.
        list.Clear();
        list.SetPipeline(fill);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, counter);
        list.Dispatch(1);
        Check(Fails(() => device.Submit(list)) == Result.InvalidArgument, "a write to a buffer in Read");

        device.Destroy(values);
        device.Destroy(counter);
        device.Destroy(look);
        device.Destroy(fill);
    }

    /// <summary>ramp writes a level as a storage texture, read back as pixels.</summary>
    static void ADispatchWritesATexture(Device device, CommandList list)
    {
        ref readonly Caps caps = ref device.Caps;
        if (caps.Limits.MaxStorageTextures == 0 || (caps.Formats[(int)Format.Rgba8Unorm].Flags & FormatFlags.Storage) == 0) return;
        Pipeline ramp = ComputePipeline(device, "ramp");
        Texture image = device.CreateTexture(new TextureDesc { Width = RampSide, Height = RampSide, Format = Format.Rgba8Unorm, Usage = Usage.Storage | Usage.Sampled });
        list.Clear();
        list.Barrier(image, Access.Storage);
        list.SetPipeline(ramp);
        list.SetStorageTexture(0, image);
        list.Dispatch(RampGroups, RampGroups);
        list.Barrier(image, Access.Read);
        device.Submit(list);
        device.ReadTexture(image, pixels.AsSpan(0, (int)(RampSide * RampSide * 4)));
        ReadOnlySpan<byte> right = Pixel(RampSide - 1, 0, RampSide), low = Pixel(0, RampSide - 1, RampSide);
        Check(right[0] == White && right[1] == 0 && right[3] == White && low[0] == 0 && low[1] == White, "a dispatch writes a texture");
        device.Destroy(image);
        device.Destroy(ramp);
    }

    /// <summary>count-pixel counts the pixels of a full-screen triangle into storage bound inside the pass.</summary>
    static void ADrawWritesStorage(Device device, CommandList list)
    {
        Texture texture = Target(device);
        GpuBuffer counter = Storage<uint>(device, [0, 0, 0, 0]);
        list.Clear();
        if (Has(device, Features.GraphicsStorage))
        {
            Pipeline count = DrawPipeline(device, new ShaderSources
            {
                HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("count-pixel"),
                SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("count-pixel"),
            });
            list.Barrier(counter, Access.Storage);
            list.BeginPass(PassDesc.To(texture));
            list.SetPipeline(count);
            list.SetStorageBuffer(0, counter);
            list.Draw(3);
            list.EndPass();
            list.Barrier(counter, Access.Read);
            device.Submit(list);
            Check(ReadWord(device, counter) == Side * Side, "a draw counts its pixels into storage");
            device.Destroy(count);
        }
        else
        {
            list.BeginPass(PassDesc.To(texture));
            list.SetStorageBuffer(0, counter);
            list.EndPass();
            Check(Fails(() => device.Submit(list)) == Result.Unsupported, "storage in a draw, refused");
        }
        device.Destroy(counter);
        device.Destroy(texture);
    }

    /// <summary>Pipelines made on other threads while this one submits, each drawn with once it is finished.</summary>
    static void PipelinesAreMadeBesideTheFrames(Device device, CommandList list)
    {
        const int Made = 8;
        if (!Has(device, Features.GraphicsStorage)) return;
        Texture texture = Target(device);
        GpuBuffer counter = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer corners = device.CreateBuffer<float>(BufferKind.Vertex, [0, 0, 1, 0, 0, 1]);
        Shader shader = device.CreateShader(new ShaderSources
        {
            HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("count-pixel"),
            SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("count-pixel"),
        });
        // Every other one through a scheduler given for it.
        var scheduler = new ConcurrentExclusiveSchedulerPair().ConcurrentScheduler;
        var making = new PipelineInMaking[Made];
        for (int at = 0; at < Made; at++)
            making[at] = device.BeginPipeline(new PipelineSetup
            {
                Shader = shader, ColorFormats = [Format.Rgba8Unorm], Cull = at % 2 == 0 ? Cull.None : Cull.Back, Depth = new DepthState { Bias = at },
                Attributes = [new VertexAttribute(0, VertexFormat.Float2)], Buffers = [new VertexBufferLayout(8)],
            }, at % 2 == 0 ? null : scheduler);
        for (int frame = 0; frame < Made; frame++)
        {
            list.Clear();
            list.BeginPass(PassDesc.To(texture));
            list.EndPass();
            device.Submit(list);
        }
        for (int at = 0; at < Made; at += 2)
        {
            Pipeline pipeline = making[at].Finish();
            Check(making[at].IsReady, "a pipeline finished is made");
            list.Clear();
            list.Barrier(counter, Access.Storage);
            list.BeginPass(PassDesc.To(texture));
            list.SetPipeline(pipeline);
            list.SetVertexBuffer(0, corners);
            list.SetStorageBuffer(0, counter);
            list.Draw(3);
            list.EndPass();
            list.Barrier(counter, Access.Read);
            device.Submit(list);
            Check(ReadWord(device, counter) == Side * Side * (uint)(at / 2 + 1), "a pipeline made beside the frames draws");
            device.Destroy(pipeline);
            device.Destroy(making[at + 1].Finish());
        }
        device.Destroy(shader);
        device.Destroy(corners);
        device.Destroy(counter);
        device.Destroy(texture);
    }

    /// <summary>Volumes and buffers of megabytes made on other threads while this one submits, each written and copied out of by a
    /// dispatch once it is finished, as one made at once is.</summary>
    static void StoresAreMadeBesideTheFrames(Device device, CommandList list)
    {
        const int Made = 6;
        const uint Words = 1 << 20;
        Texture texture = Target(device);
        var scheduler = new ConcurrentExclusiveSchedulerPair().ConcurrentScheduler;
        var desc = new TextureDesc { Dimension = Dimension.D3, Width = 128, Height = 128, DepthOrLayers = 32, Format = Format.Rgba8Unorm, Usage = Usage.Sampled | Usage.Storage };
        var volumes = new TextureInMaking[Made];
        var buffers = new BufferInMaking[Made];
        for (int at = 0; at < Made; at++)
        {
            volumes[at] = device.BeginTexture(desc, "a volume", at % 2 == 0 ? null : scheduler);
            buffers[at] = device.BeginBuffer(BufferKind.Storage, Words * sizeof(uint), label: "a buffer", scheduler: at % 2 == 0 ? null : scheduler);
        }
        for (int frame = 0; frame < Made; frame++)
        {
            list.Clear();
            list.BeginPass(PassDesc.To(texture));
            list.EndPass();
            device.Submit(list);
        }
        Span<byte> slice = stackalloc byte[128 * 128 * 4];
        for (int at = Made - 1; at >= 0; at--)
        {
            Texture volume = volumes[at].Finish();
            GpuBuffer buffer = buffers[at].Finish();
            Check(volumes[at].IsReady && buffers[at].IsReady && device.InfoOf(volume).DepthOrLayers == 32, "a store finished is made, in the shape asked");
            device.WriteTexture(volume, (ReadOnlySpan<byte>)[(byte)at, 2, 3, 4], new TextureRegion(0, 127, 127, 31, 1, 1, 1));
            device.ReadTexture(volume, slice, new Subresource(0, 31));
            Check(slice[^4] == at && slice[^1] == 4, "a volume made beside the frames keeps what is written");
            device.UpdateBuffer<uint>(buffer, (Words - 1) * sizeof(uint), [(uint)at + 7]);
            Check(ReadWord(device, buffer, (Words - 1) * sizeof(uint)) == (uint)at + 7, "and so does a buffer");
            device.Destroy(volume);
            device.Destroy(buffer);
        }
        device.Destroy(texture);
    }

    // ---- Indirect ------------------------------------------------------------

    /// <summary>Six vertices a column, the columns one after another: a draw's first vertex picks its column.</summary>
    static GpuBuffer ColumnsOf(Device device)
    {
        const int Corners = 6;
        ReadOnlySpan<float> corners = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1];
        Span<float> positions = stackalloc float[(int)Columns * Corners * 2];
        for (int column = 0; column < Columns; column++)
            for (int corner = 0; corner < Corners; corner++)
            {
                positions[(column * Corners + corner) * 2] = (column + corners[corner * 2]) / Columns * 2.0f - 1.0f;
                positions[(column * Corners + corner) * 2 + 1] = corners[corner * 2 + 1] * 2.0f - 1.0f;
            }
        return device.CreateBuffer<float>(BufferKind.Vertex, positions);
    }

    /// <summary>
    /// arguments writes four draws (a column each), a count of two and a
    /// dispatch of three groups: drawn all, as many as the count says, from
    /// arguments the CPU wrote by index, and dispatched.
    /// </summary>
    static void IndirectCommandsReadTheirArguments(Device device, CommandList list)
    {
        uint drawBytes = (uint)Unsafe.SizeOf<DrawArguments>();
        const uint IndexedGroups = 3;
        GpuBuffer typed = device.CreateBuffer<DrawIndexedArguments>(BufferKind.Vertex, [new(6, 1, 12, 0, 0)], usage: BufferUsage.Indirect); // column 2
        list.Clear();
        if (!Has(device, Features.Indirect))
        {
            list.DrawIndirect(typed);
            Check(Fails(() => device.Submit(list)) != Result.Ok, "an indirect draw, refused");
            device.Destroy(typed);
            return;
        }
        Pipeline arguments = ComputePipeline(device, "arguments"), fill = ComputePipeline(device, "fill");
        Pipeline columns = DrawPipeline(device, new ShaderSources
        {
            HlslVertex = Hlsl("position-vertex"), HlslFragment = Hlsl("white-pixel"),
            SpirvVertex = Spirv("position-vertex"), SpirvFragment = Spirv("white-pixel"),
        }, positions: true);
        Texture texture = Target(device);
        GpuBuffer corners = ColumnsOf(device);
        GpuBuffer draws = Storage(device, Columns * drawBytes, BufferUsage.Indirect), count = Storage(device, 4, BufferUsage.Indirect);
        GpuBuffer dispatch = Storage<DispatchArguments>(device, [default], BufferUsage.Indirect);
        GpuBuffer values = Storage(device, IndexedGroups * Group * 4), counter = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [0, 0, 0, 0]);
        Span<ushort> indices = stackalloc ushort[(int)Columns * 6];
        for (int i = 0; i < indices.Length; i++) indices[i] = (ushort)i;
        GpuBuffer index = device.CreateBuffer<ushort>(BufferKind.Index, indices);

        list.Barrier(draws, Access.Storage);
        list.Barrier(count, Access.Storage);
        list.Barrier(dispatch, Access.Storage);
        list.SetPipeline(arguments);
        list.SetStorageBuffer(0, draws);
        list.SetStorageBuffer(1, count);
        list.SetStorageBuffer(2, dispatch);
        list.Dispatch(1);
        list.Barrier(draws, Access.Read);
        list.Barrier(count, Access.Read);
        list.Barrier(dispatch, Access.Read);
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(columns);
        list.SetVertexBuffer(0, corners);
        list.DrawIndirect(draws, 0, Columns, drawBytes);
        list.EndPass();
        device.Submit(list);
        Check(WhiteColumns(device, texture) == 0xF, "draws a dispatch wrote");

        list.Clear();
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(columns);
        list.SetVertexBuffer(0, corners);
        list.DrawIndirect(draws, 0, Columns, drawBytes, count);
        list.EndPass();
        if (Has(device, Features.IndirectCount))
        {
            device.Submit(list);
            Check(WhiteColumns(device, texture) == 0x3, "as many draws as the count buffer says");
        }
        else
        {
            Check(Fails(() => device.Submit(list)) == Result.Unsupported, "a count buffer, refused");
        }

        list.Clear();
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(columns);
        list.SetVertexBuffer(0, corners);
        list.SetIndexBuffer(index);
        list.DrawIndexedIndirect(typed);
        list.EndPass();
        device.Submit(list);
        Check(WhiteColumns(device, texture) == 0x4, "an indexed draw the CPU wrote");

        list.Clear();
        list.Barrier(values, Access.Storage);
        list.Barrier(counter, Access.Storage);
        list.SetPipeline(fill);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, counter);
        list.DispatchIndirect(dispatch);
        list.Barrier(counter, Access.Read);
        device.Submit(list);
        Check(ReadWord(device, counter) == IndexedGroups * Group, "a dispatch of the groups a buffer says");

        foreach (GpuBuffer buffer in (ReadOnlySpan<GpuBuffer>)[typed, corners, draws, count, dispatch, values, counter, look, index]) device.Destroy(buffer);
        device.Destroy(arguments);
        device.Destroy(fill);
        device.Destroy(columns);
        device.Destroy(texture);
    }

    // ---- Mesh shaders --------------------------------------------------------

    /// <summary>columns-mesh draws a column a workgroup; behind columns-task, two from the third on; and indirectly.</summary>
    static void MeshletsDraw(Device device, CommandList list)
    {
        var mesh = new ShaderSources
        {
            SpirvFragment = Spirv("white-pixel"), SpirvMesh = Spirv("columns-mesh"),
            DxilFragment = Dxil("white-pixel"), DxilMesh = Dxil("columns-mesh"),
        };
        if (!Has(device, Features.MeshShaders))
        {
            Check(Fails(() => device.CreateShader(mesh)) == Result.Unsupported, "mesh shaders, refused");
            return;
        }
        Pipeline plain = DrawPipeline(device, mesh);
        Pipeline behind = DrawPipeline(device, new ShaderSources
        {
            SpirvFragment = Spirv("white-pixel"), SpirvTask = Spirv("columns-task"), SpirvMesh = Spirv("columns-mesh-task"),
            DxilFragment = Dxil("white-pixel"), DxilTask = Dxil("columns-task"), DxilMesh = Dxil("columns-mesh-task"),
        });
        Texture texture = Target(device);
        GpuBuffer groups = device.CreateBuffer<DispatchArguments>(BufferKind.Vertex, [new(2, 1, 1)], usage: BufferUsage.Indirect);
        (Pipeline Pipeline, Action<CommandList> Draw, uint Columns, string What)[] draws =
        [
            (plain, l => l.DrawMesh(Columns), 0xF, "a column a workgroup"),
            (behind, l => l.DrawMesh(1), 0xC, "behind a task shader"),
            (plain, l => l.DrawMeshIndirect(groups), 0x3, "as many groups as a buffer says"),
        ];
        foreach (var (pipeline, draw, columns, what) in draws)
        {
            list.Clear();
            list.BeginPass(PassDesc.To(texture));
            list.SetPipeline(pipeline);
            draw(list);
            list.EndPass();
            device.Submit(list);
            Check(WhiteColumns(device, texture) == columns, "meshlets: " + what);
        }
        device.Destroy(groups);
        device.Destroy(texture);
        device.Destroy(plain);
        device.Destroy(behind);
    }

    // ---- Bindless ------------------------------------------------------------

    /// <summary>Four one-texel textures in a table; the uniform picks which is drawn.</summary>
    static void ATablePicksByIndex(Device device, CommandList list)
    {
        const int Textures = 4, Samplers = 2;
        if (!Has(device, Features.Bindless))
        {
            Check(Fails(() => device.CreateBindless(Textures, Samplers)) == Result.Unsupported, "a bindless table, refused");
            return;
        }
        Bindless table = device.CreateBindless(Textures, Samplers, "colours");
        byte[][] colors = [[White, 0, 0, White], [0, White, 0, White], [0, 0, White, White], [White, White, White, White]];
        var textures = new Texture[Textures];
        for (uint i = 0; i < Textures; i++)
        {
            textures[i] = device.CreateTexture(new TextureDesc { Width = 1, Height = 1, Format = Format.Rgba8Unorm }, colors[i]);
            device.Put(table, i, textures[i]);
        }
        var samplers = new Sampler[Samplers];
        for (uint i = 0; i < Samplers; i++)
        {
            samplers[i] = device.CreateSampler(default);
            device.Put(table, i, samplers[i]);
        }
        Check(Fails(() => device.Put(table, Textures, textures[0])) == Result.InvalidArgument, "an index past the table");

        Pipeline picked = DrawPipeline(device, new ShaderSources
        {
            HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("bindless-pixel"),
            SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("bindless-pixel"),
        });
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [2, 1, 0, 0]);
        Texture texture = Target(device);
        list.Clear();
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(picked);
        list.SetBindless(table);
        list.SetUniformBuffer(0, look);
        list.Draw(3);
        list.EndPass();
        device.Submit(list);
        device.ReadTexture(texture, pixels);
        Check(Pixel(Side / 2, Side / 2).SequenceEqual(colors[2]), "a table picks by index");

        device.Destroy(texture);
        device.Destroy(look);
        device.Destroy(picked);
        device.Destroy(table);
        foreach (Sampler sampler in samplers) device.Destroy(sampler);
        foreach (Texture each in textures) device.Destroy(each);
    }

    // ---- The compute queue ---------------------------------------------------

    /// <summary>fill on the compute queue; scale on the graphics queue after its fence; the CPU waits for the second.</summary>
    static void TheComputeQueueRunsBeside(Device device, CommandList list)
    {
        list.Clear();
        if (!Has(device, Features.AsyncCompute))
        {
            Check(Fails(() => device.SubmitTo(Queue.Compute, list)) == Result.Unsupported, "the compute queue, refused");
            return;
        }
        Pipeline fill = ComputePipeline(device, "fill"), scale = ComputePipeline(device, "scale");
        GpuBuffer values = Storage(device, Group * 4), counter = Storage<uint>(device, [0, 0, 0, 0]), doubled = Storage(device, Group * 4);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [Bias, 0, 0, 0]);

        list.Barrier(values, Access.Storage);
        list.Barrier(counter, Access.Storage);
        list.SetPipeline(fill);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, counter);
        list.Dispatch(1);
        list.Barrier(values, Access.Read);
        list.Barrier(counter, Access.Read);
        Fence filled = device.SubmitTo(Queue.Compute, list);
        Check(!filled.IsNone, "a fence from the compute queue");

        list.Clear();
        list.Barrier(values, Access.Storage);
        list.Barrier(doubled, Access.Storage);
        list.SetPipeline(scale);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, doubled);
        list.Dispatch(1);
        list.Barrier(values, Access.Read);
        list.Barrier(doubled, Access.Read);
        Fence scaled = device.SubmitTo(Queue.Graphics, list, filled);
        device.Wait(scaled);
        Check(device.Reached(scaled) && device.Reached(filled), "both fences reached");
        Check(ReadWord(device, doubled) == 2 * Bias && ReadWord(device, doubled, (Group - 1) * 4) == 2 * ((Group - 1) * 3 + Bias)
              && ReadWord(device, counter) == Group, "the graphics queue saw what the compute queue wrote");

        foreach (GpuBuffer buffer in (ReadOnlySpan<GpuBuffer>)[values, counter, doubled, look]) device.Destroy(buffer);
        device.Destroy(fill);
        device.Destroy(scale);
    }

    // ---- The pipeline cache --------------------------------------------------

    const int CacheKeyBytes = 32;

    /// <summary>fx_rhi_shader_cache, with the callbacks this test gives it.</summary>
    struct NativeCache
    {
        public nint Context;
        public delegate* unmanaged<nint, byte*, byte**, nuint*, byte> Load;
        public delegate* unmanaged<nint, byte*, void> Release;
        public delegate* unmanaged<nint, byte*, byte*, nuint, void> Store;
        public nint KeepSource;
    }

    /// <summary>
    /// A cache in memory, which tells what the backend keeps there of its own
    /// (a pipeline cache, under a magic of "FX") from compiled shaders.
    /// </summary>
    sealed class MemoryCache
    {
        public readonly Dictionary<string, nint> Kept = new();
        public readonly Dictionary<string, nuint> Sizes = new();
        /// <summary>What was stored over: it may still be held.</summary>
        public readonly List<nint> Old = [];
        public int PipelineHits, PipelineStores, Stores, Held;
    }

    static MemoryCache? cacheInUse;

    static bool IsPipelines(byte* bytes, nuint size) => size > 2 && bytes[0] == (byte)'F' && bytes[1] == (byte)'X';
    static string KeyOf(byte* key) => Convert.ToHexString(new ReadOnlySpan<byte>(key, CacheKeyBytes));

    [UnmanagedCallersOnly]
    static byte CacheLoad(nint context, byte* key, byte** bytes, nuint* size)
    {
        MemoryCache cache = cacheInUse!;
        string name = KeyOf(key);
        lock (cache)
        {
            if (!cache.Kept.TryGetValue(name, out nint kept)) return 0;
            *bytes = (byte*)kept;
            *size = cache.Sizes[name];
            if (IsPipelines(*bytes, *size)) cache.PipelineHits++;
            cache.Held++;
            return 1;
        }
    }

    [UnmanagedCallersOnly]
    static void CacheRelease(nint context, byte* bytes)
    {
        lock (cacheInUse!) cacheInUse!.Held--;
    }

    [UnmanagedCallersOnly]
    static void CacheStore(nint context, byte* key, byte* bytes, nuint size)
    {
        MemoryCache cache = cacheInUse!;
        string name = KeyOf(key);
        lock (cache)
        {
            if (cache.Kept.TryGetValue(name, out nint old)) cache.Old.Add(old);
            void* copy = NativeMemory.Alloc(size);
            Buffer.MemoryCopy(bytes, copy, (long)size, (long)size);
            cache.Kept[name] = (nint)copy;
            cache.Sizes[name] = size;
            cache.Stores++;
            if (IsPipelines(bytes, size)) cache.PipelineStores++;
        }
    }

    /// <summary>A pipeline made, kept at close and found by the next device, from SPIR-V and DXIL; and another one after that, which is
    /// kept beside it while what the cache gave is still held.</summary>
    static void PipelinesAreKept(DeviceDesc desc)
    {
        var kept = cacheInUse = new MemoryCache();
        var cache = new NativeCache { Load = &CacheLoad, Store = &CacheStore, Release = &CacheRelease };
        desc.ShaderCache = (nint)(&cache);
        var stores = new int[4];
        for (int round = 0; round < stores.Length; round++)
        {
            using (Device device = Device.Open(desc))
            {
                Shader shader = device.CreateShader(new ShaderSources { SpirvCompute = Spirv("fill"), DxilCompute = Dxil("fill") });
                device.CreateComputePipeline(shader);
                if (round < 2) continue;
                DrawPipeline(device, new ShaderSources { HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("white-pixel"), SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("white-pixel") });
            }
            stores[round] = kept.PipelineStores;
            Check(round == 0 ? kept.PipelineHits == 0 && kept.PipelineStores >= 1 : kept.PipelineHits >= 1, "a pipeline kept and found");
            Check(kept.Held == 0, "what the cache gave is let go");
        }
        Check(stores[2] > stores[1], "a pipeline made beside those that were kept is kept with them");
        foreach (nint bytes in kept.Kept.Values.Concat(kept.Old)) NativeMemory.Free((void*)bytes);
        cacheInUse = null;
    }

    // ---- HDR surfaces --------------------------------------------------------

    [DllImport("user32", ExactSpelling = true)]
    static extern nint CreateWindowExA(uint exStyle, byte* className, byte* title, uint style, int x, int y, int width, int height,
                                       nint parent, nint menu, nint instance, nint parameter);

    [DllImport("user32", ExactSpelling = true)]
    static extern int DestroyWindow(nint window);

    [DllImport("user32", ExactSpelling = true)]
    static extern int SetWindowPos(nint window, nint after, int x, int y, int width, int height, uint flags);

    /// <summary>sRGB always; each colour space the display takes now, set, cleared into and presented, in the format it says.</summary>
    static void ASurfaceChangesColourSpace(Device device, CommandList list)
    {
        nint window;
        fixed (byte* className = "STATIC\0"u8, title = "fluxion-rhi\0"u8)
            window = CreateWindowExA(0, className, title, PopupWindow, 0, 0, (int)Side, (int)Side, 0, 0, 0, 0);
        Check(window != 0, "a window");
        Surface surface = device.CreateSurface(new SurfaceDesc { NativeWindow = window, Width = Side, Height = Side });
        uint spaces = device.ColorSpacesOf(surface);
        Check((spaces & 1u << (int)ColorSpace.Srgb) != 0, "sRGB always");
        if (!Has(device, Features.Hdr)) Check(spaces == 1u << (int)ColorSpace.Srgb, "sRGB alone without HDR");
        Console.Write("    colour spaces: sRGB");
        foreach ((ColorSpace space, Format format) in (ReadOnlySpan<(ColorSpace, Format)>)[(ColorSpace.ScRgb, Format.Rgba16Float), (ColorSpace.Hdr10, Format.Rgb10A2Unorm)])
        {
            if ((spaces & 1u << (int)space) == 0)
            {
                Check(Fails(() => device.SetColorSpace(surface, space)) == Result.Unsupported, "a colour space the display does not take");
                continue;
            }
            Console.Write(space == ColorSpace.ScRgb ? " scRGB" : " HDR10");
            device.SetColorSpace(surface, space);
            Check(device.FormatOf(surface) == format, "the surface's format in " + space);
            list.Clear();
            list.BeginPass(PassDesc.To(surface));
            list.EndPass();
            device.Submit(list);
            device.Present(surface);
        }
        Console.WriteLine();
        device.SetColorSpace(surface, ColorSpace.Srgb);
        device.Destroy(surface);
        DestroyWindow(window);
    }

    /// <summary>A device that made a surface and never drew into it closes, its surface's size following the window. The
    /// Direct3D 12 debug layer is on in this process since the Direct3D 12 devices, and NVIDIA's Vulkan driver leaves work
    /// behind for it to find in vkDestroyDevice where a device made a swap chain and never presented.</summary>
    static void ASurfaceNeverDrawnIntoCloses(DeviceDesc desc)
    {
        const uint half = Side / 2;
        using Device device = Device.Open(desc);
        nint window;
        fixed (byte* className = "STATIC\0"u8, title = "fluxion-rhi\0"u8)
            window = CreateWindowExA(0, className, title, PopupWindow, 0, 0, (int)Side, (int)Side, 0, 0, 0, 0);
        Check(window != 0, "a window");
        Surface surface = device.CreateSurface(new SurfaceDesc { NativeWindow = window, Width = Side, Height = Side });
        Check(device.SizeOf(surface) == (Side, Side), "a surface never drawn into is the window's size");
        Format format = device.FormatOf(surface);
        Check(format == Format.Rgba8Unorm || format == Format.Bgra8Unorm, "a surface never drawn into has its format");
        Check(SetWindowPos(window, 0, 0, 0, (int)half, (int)half, KeepPlaceOrderAndFocus) != 0, "the window made smaller");
        device.Resize(surface, half, half);
        Check(device.SizeOf(surface) == (half, half), "a surface never drawn into follows its window");
        device.Destroy(surface);
        DestroyWindow(window);
    }

    /// <summary>Two HLSL stages compiled ahead at once, on two threads with no device, into the cache Direct3D 11
    /// then reads: nothing is compiled again. Where there is no HLSL compiler there is nothing to do it.</summary>
    static void HlslIsCompiledAhead()
    {
        const string vertex = "float4 main(uint id : SV_VertexID) : SV_Position { return float4(id, 0, 0, 1); }";
        const string fragment = "float4 main() : SV_Target { return float4(1, 0, 0, 1); }";
        var kept = cacheInUse = new MemoryCache();
        var cache = new NativeCache { Load = &CacheLoad, Store = &CacheStore };
        nint hooks = (nint)(&cache);
        var results = new Result[2];
        Parallel.Invoke(() => results[0] = Rhi.PrecompileHlsl(hooks, HlslTarget.Vertex, vertex),
                        () => results[1] = Rhi.PrecompileHlsl(hooks, HlslTarget.Fragment, fragment));
        if (results[0] == Result.Unsupported) return;
        Check(results[0] == Result.Ok && results[1] == Result.Ok && kept.Stores == 2, "two stages compiled ahead at once");
        Check(Rhi.PrecompileHlsl(hooks, HlslTarget.Fragment, fragment) == Result.Ok && kept.Stores == 2, "a stage compiled ahead once");
        Check(Rhi.PrecompileHlsl(hooks, HlslTarget.Fragment, "this is not hlsl") == Result.ShaderFailed && kept.Stores == 2,
              "a stage that does not compile keeps nothing");
        using var device = Device.Open(new DeviceDesc { Backend = Backend.D3D11, Software = true, ShaderCache = hooks });
        Check(device.ShaderCache == hooks, "a device says the cache it was opened with");
        device.Destroy(device.CreateShader(new ShaderSources { HlslVertex = vertex, HlslFragment = fragment }));
        Check(kept.Stores == 2, "Direct3D 11 found the stages compiled ahead");
        Check(device.PrecompileHlsl(HlslTarget.Compute, "[numthreads(1, 1, 1)] void main() {}") == Result.Ok && kept.Stores == 3,
              "a device compiles ahead into its own cache");
        foreach (nint bytes in kept.Kept.Values) NativeMemory.Free((void*)bytes);
    }

    // ---- Each card -----------------------------------------------------------

    /// <summary>The device's handles and format names are there, and its LUID opens the same card again.</summary>
    static void TheDeviceNamesItsHandles(Device device, Backend backend)
    {
        bool vulkan = backend == Backend.Vulkan;
        Check(device.Native is { Device: not 0 }, "the device names its handle");
        Check(device.NativeFormat(Format.Rgba8UnormSrgb) == (vulkan ? 43 : 29), "the sRGB format's native name");
        if (vulkan) return;
        ulong luid = device.Native!.Value.AdapterLuid;
        Check(luid != 0, "a Direct3D device names its card");
        using Device again = Device.Open(new DeviceDesc { Backend = backend, Debug = true, AdapterLuid = luid });
        Check(again.Native!.Value.AdapterLuid == luid, "the LUID opens the same card");
    }

    /// <summary>A target's own image wrapped as a second texture: cleared through the wrapper, read back through the owner.</summary>
    static void AWrappedImageIsDrawnInto(Device device, CommandList list)
    {
        Texture target = Target(device);
        var shape = new TextureDesc { Width = Side, Height = Side, Format = Format.Rgba8Unorm, Usage = Usage.RenderTarget | Usage.Sampled };
        Texture wrapped = device.Wrap(new OutsideTextureDesc { Image = device.NativeOf(target), Texture = shape, State = OutsideState.Sampled }, "wrapped");
        PassDesc pass = PassDesc.To(wrapped);
        pass.Colors[0].ClearColor = new Color4(1, 0, 1, 1);
        list.Clear();
        list.BeginPass(pass);
        list.EndPass();
        device.Submit(list);
        device.Destroy(wrapped);
        device.ReadTexture(target, pixels);
        ReadOnlySpan<byte> centre = Pixel(Side / 2, Side / 2);
        Check(centre[0] == White && centre[1] == 0 && centre[2] == White && centre[3] == White, "a wrapped image is drawn into");
        device.Destroy(target);
    }

    /// <summary>A picture made to be shared, opened again on the same device: cleared through the one, found in the other once
    /// the fence says so.</summary>
    static void APictureIsShared(Device device, CommandList list)
    {
        if (!Has(device, Features.MakesShared)) return;
        var shape = new TextureDesc { Width = Side, Height = Side, Format = Format.Rgba8Unorm };
        Texture own = device.CreateShared(shape, out nint handle, "shared"), opened = device.OpenShared(handle, shape);
        SharedFence fence = device.CreateSharedFence(out nint fenceHandle), openedFence = device.OpenSharedFence(fenceHandle);
        CloseHandle(handle);
        CloseHandle(fenceHandle);
        PassDesc pass = PassDesc.To(opened);
        pass.Colors[0].ClearColor = new Color4(0, 1, 1, 1);
        list.Clear();
        list.BeginPass(pass);
        list.EndPass();
        device.Submit(list);
        device.Signal(openedFence, 1);
        Check(SpinWait.SpinUntil(() => device.ValueOf(fence) == 1, TimeSpan.FromSeconds(5)), "a shared fence is reached");
        Check(Fails(() => device.Signal(openedFence, 1)) == Result.InvalidArgument, "a shared fence only grows");
        device.ReadTexture(own, pixels);
        ReadOnlySpan<byte> centre = Pixel(Side / 2, Side / 2);
        Check(centre[0] == 0 && centre[1] == White && centre[2] == White, "a shared picture is drawn into");
        device.Destroy(own);
        device.Destroy(opened);
        device.Destroy(fence);
        device.Destroy(openedFence);
    }

    [DllImport("kernel32", ExactSpelling = true)] static extern int CloseHandle(nint handle);

    /// <summary>A cleared frame flushed to the queue, then a flush with nothing open: neither throws, and the frame after
    /// them goes through.</summary>
    static void AFrameAfterAFlushGoesThrough(Device device, CommandList list)
    {
        Texture target = Target(device);
        PassDesc pass = PassDesc.To(target);
        pass.Colors[0].ClearColor = new Color4(1, 0, 0, 1);
        list.Clear();
        list.BeginPass(pass);
        list.EndPass();
        device.Submit(list);
        device.Flush();
        device.Flush();
        pass.Colors[0].ClearColor = new Color4(0, 0, 1, 1);
        list.Clear();
        list.BeginPass(pass);
        list.EndPass();
        device.Submit(list);
        device.ReadTexture(target, pixels);
        ReadOnlySpan<byte> centre = Pixel(Side / 2, Side / 2);
        Check(centre[0] == 0 && centre[1] == 0 && centre[2] == White && centre[3] == White, "a frame after a flush goes through");
        device.Destroy(target);
    }

    /// <summary>Nothing is passed before it was handed over, and asking does not hand it over; a device that keeps no count
    /// is past everything.</summary>
    static void APointIsPassedOnceTheCardIs(Device device, Backend backend, CommandList list)
    {
        Texture target = Target(device);
        list.Clear();
        list.Name("cleared");
        list.BeginPass(PassDesc.To(target));
        list.EndPass();
        device.Submit(list);
        WorkPoint point = device.PointNow();
        bool uncounted = backend == Backend.D3D11;
        Check(device.HasPassed(default) && device.HasPassed(point) == uncounted && device.HasPassed(point) == uncounted, "a point is not passed while its list is open");
        device.ReadTexture(target, pixels);
        Check(device.HasPassed(point), "a point is passed once its picture is read back");
        device.Destroy(target);
    }

    /// <summary>A card that gets nothing done is told of, by the name of what it was at, on the thread that waits, and what
    /// the program throws there goes nowhere: Direct3D 12's software device, whose queue waits for a fence of the test's
    /// own until it was told of.</summary>
    static void ACardThatStandsStillIsToldOf(CommandList list)
    {
        const int CreateFence = 36, QueueWait = 15, FenceSignal = 10, Release = 2; // where the calls are in their tables
        nint gate = 0;
        string said = "";
        int thread = 0;
        void Tell(string sentence)
        {
            said = sentence;
            thread = Environment.CurrentManagedThreadId;
            ((delegate* unmanaged<nint, ulong, int>)(*(void***)gate)[FenceSignal])(gate, 1);
            throw new InvalidOperationException("what a program throws as it is told");
        }
        Device device;
        try { device = Device.Open(new DeviceDesc { Backend = Backend.D3D12, Software = true }, Tell); }
        catch (RhiException) { return; }
        NativeDevice native = device.Native!.Value;
        var fence = new Guid("0a753dcf-c4d8-4b91-adf6-be5a60d95a76"); // ID3D12Fence
        nint made;
        Check(((delegate* unmanaged<nint, ulong, uint, Guid*, nint*, int>)(*(void***)native.Device)[CreateFence])(native.Device, 0, 0, &fence, &made) == 0, "a fence to wait behind");
        gate = made;
        Check(((delegate* unmanaged<nint, nint, ulong, int>)(*(void***)native.Queue)[QueueWait])(native.Queue, gate, 1) == 0, "a queue that waits");
        Texture target = Target(device);
        list.Clear();
        list.Name("the sun's shadows");
        list.BeginPass(PassDesc.To(target));
        list.EndPass();
        device.Submit(list);
        device.ReadTexture(target, pixels);
        Console.WriteLine($"c#: {said}");
        Check(said.Contains("nothing done for") && said.Contains("\"the sun's shadows\"") && thread == Environment.CurrentManagedThreadId, "a card that stands still is told of");
        device.Dispose();
        ((delegate* unmanaged<nint, uint>)(*(void***)gate)[Release])(gate);
    }

    /// <summary>count-pixel runs once for four pixels under a picture of 2x2, and for each in the pass after, which names none.</summary>
    static void APictureSetsTheShadingRate(Device device, CommandList list)
    {
        Limits limits = device.Caps.Limits;
        if (!Has(device, Features.ShadingRate))
        {
            Check(limits.ShadingRateTile == 0 && Fails(() => device.CreateTexture(new TextureDesc { Width = 1, Height = 1, Format = Format.R8Uint, Usage = Usage.ShadingRate })) == Result.Unsupported, "a shading rate picture, refused");
            return;
        }
        Check(limits.HasRate(ShadingRate.Shade1x1) && limits.HasRate(ShadingRate.Shade2x2), "every device with rates has these");
        uint tiles = (Side + limits.ShadingRateTile - 1) / limits.ShadingRateTile;
        var rates = new ShadingRate[tiles * tiles];
        Array.Fill(rates, ShadingRate.Shade2x2);
        Texture picture = device.CreateTexture(new TextureDesc { Width = tiles, Height = tiles, Format = Format.R8Uint, Usage = Usage.ShadingRate }, MemoryMarshal.AsBytes(rates.AsSpan()));
        Texture texture = Target(device);
        Pipeline count = DrawPipeline(device, new ShaderSources { HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("count-pixel") });
        GpuBuffer coarse = Storage<uint>(device, [0]), fine = Storage<uint>(device, [0]);
        PassDesc pass = PassDesc.To(texture);
        pass.ShadingRate = picture;
        list.Clear();
        list.Barrier(coarse, Access.Storage);
        list.Barrier(fine, Access.Storage);
        list.BeginPass(pass);
        list.SetPipeline(count);
        list.SetStorageBuffer(0, coarse);
        list.Draw(3);
        list.EndPass();
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(count);
        list.SetStorageBuffer(0, fine);
        list.Draw(3);
        list.EndPass();
        list.Barrier(coarse, Access.Read);
        list.Barrier(fine, Access.Read);
        device.Submit(list);
        Check(ReadWord(device, coarse) == Side * Side / 4, "a picture of 2x2 shades four pixels at once");
        Check(ReadWord(device, fine) == Side * Side, "the pass after it shades each");
        device.Destroy(coarse);
        device.Destroy(fine);
        device.Destroy(count);
        device.Destroy(picture);
        device.Destroy(texture);
    }

    /// <summary>Compute pipelines made on other threads while this one submits, the last of them dispatched.</summary>
    static void ComputePipelinesAreMadeBesideTheFrames(Device device, CommandList list)
    {
        const int Made = 8;
        Shader shader = device.CreateShader(new ShaderSources { HlslCompute = Hlsl("fill"), SpirvCompute = Spirv("fill") });
        var making = new PipelineInMaking[Made];
        for (int at = 0; at < Made; at++) making[at] = device.BeginComputePipeline(shader, "fill");
        list.Clear();
        device.Submit(list);
        for (int at = 1; at < Made; at++) device.Destroy(making[at].Finish());
        Pipeline fill = making[0].Finish();
        Check(making[0].IsReady, "a compute pipeline finished is made");
        // The pipeline keeps what it needs.
        device.Destroy(shader);
        Check(Fails(() => device.BeginComputePipeline(shader)) == Result.InvalidHandle, "a compute pipeline of a shader that is gone, refused");
        FillsABuffer(device, list, fill, "a compute pipeline made beside the frames runs");
        device.Destroy(fill);

        Shader draws = device.CreateShader(new ShaderSources
        {
            HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("white-pixel"), SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("white-pixel"),
        });
        Check(Fails(() => device.BeginComputePipeline(draws)) == Result.InvalidArgument, "a compute pipeline of a shader that draws, refused");
        device.Destroy(draws);
    }

    static void FillsABuffer(Device device, CommandList list, Pipeline fill, string what)
    {
        GpuBuffer values = Storage(device, Group * 4), counter = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [Bias, 0, 0, 0]);
        list.Clear();
        list.Barrier(values, Access.Storage);
        list.Barrier(counter, Access.Storage);
        list.SetPipeline(fill);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, values);
        list.SetStorageBuffer(1, counter);
        list.Dispatch(1);
        list.Barrier(values, Access.Read);
        list.Barrier(counter, Access.Read);
        device.Submit(list);
        Check(ReadWord(device, counter) == Group && ReadWord(device, values, 4) == 3 + Bias, what);
        device.Destroy(values);
        device.Destroy(counter);
        device.Destroy(look);
    }

    /// <summary>A device that only compiles, open beside one that draws and before any: it makes both kinds of pipelines and closes.</summary>
    const Features OfShaders = Features.Compute | Features.GraphicsStorage | Features.MeshShaders | Features.Bindless | Features.RayQueries;

    static void ADeviceOnlyCompiles(DeviceDesc desc, Features drawing)
    {
        desc.CompilesOnly = true;
        for (int time = 0; time < 2; time++)
        {
            using Device compiles = Device.Open(desc);
            Check((compiles.Caps.Features & OfShaders) == (drawing & OfShaders), "a device that only compiles takes the shaders of one that draws");
            compiles.Destroy(ComputePipeline(compiles, "fill"));
            if (!Has(compiles, Features.GraphicsStorage)) continue;
            Pipeline draws = DrawPipeline(compiles, new ShaderSources
            {
                HlslVertex = Hlsl("fullscreen-vertex"), HlslFragment = Hlsl("count-pixel"), SpirvVertex = Spirv("fullscreen-vertex"), SpirvFragment = Spirv("count-pixel"),
            });
            Check(!draws.Equals(default(Pipeline)), "a device that only compiles makes a pipeline");
            compiles.Destroy(draws);
        }
    }

    static void BeyondDrawingOnEachCard()
    {
        string[] names = ["compute", "graphics-storage", "indirect", "indirect-count", "mesh", "bindless", "async-compute", "pipeline-cache", "hdr", "upscale", "ray-structures", "ray-queries", "shading-rate", "opens-shared", "makes-shared"];
        var list = new CommandList(32);
        ACardThatStandsStillIsToldOf(list);
        foreach (Backend backend in (ReadOnlySpan<Backend>)[Backend.D3D11, Backend.D3D12, Backend.Vulkan])
            foreach (Adapter adapter in (ReadOnlySpan<Adapter>)[Adapter.HighPerformance, Adapter.LowPower])
            {
                var desc = new DeviceDesc { Backend = backend, Debug = true, Adapter = adapter };
                Device device;
                try { device = Device.Open(desc); }
                catch (RhiException) { continue; }
                Console.Write($"c#: {device.Info.Name} on {device.Info.Renderer}\n    has:");
                for (int bit = 0; bit < names.Length; bit++)
                    if (Has(device, (Features)((uint)Features.Compute << bit))) Console.Write(" " + names[bit]);
                Console.WriteLine();
                TheDeviceNamesItsHandles(device, backend);
                AWrappedImageIsDrawnInto(device, list);
                APictureIsShared(device, list);
                AFrameAfterAFlushGoesThrough(device, list);
                APointIsPassedOnceTheCardIs(device, backend, list);
                if (!Has(device, Features.Compute))
                {
                    device.Dispose();
                    continue;
                }
                ADispatchFillsABuffer(device, list);
                ADispatchWritesATexture(device, list);
                ADrawWritesStorage(device, list);
                PipelinesAreMadeBesideTheFrames(device, list);
                ComputePipelinesAreMadeBesideTheFrames(device, list);
                ADeviceOnlyCompiles(desc, device.Caps.Features);
                StoresAreMadeBesideTheFrames(device, list);
                IndirectCommandsReadTheirArguments(device, list);
                MeshletsDraw(device, list);
                ATablePicksByIndex(device, list);
                TheComputeQueueRunsBeside(device, list);
                APictureSetsTheShadingRate(device, list);
                FluxionShaderOnThisCard(device, list);
                ASurfaceChangesColourSpace(device, list);
                bool caches = Has(device, Features.PipelineCache);
                Features drawing = device.Caps.Features;
                device.Dispose();
                ADeviceOnlyCompiles(desc, drawing);
                if (caches) PipelinesAreKept(desc);
                ASurfaceNeverDrawnIntoCloses(desc);
            }
    }
}

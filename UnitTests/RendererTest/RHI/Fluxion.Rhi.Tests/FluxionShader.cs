// SPDX-License-Identifier: MIT OR Apache-2.0
// Shaders Fluxion Shader compiles, run on each Direct3D and Vulkan card: the
// .fxs files in Data/Base/Shaders/Tests, embedded, compiled here to HLSL 5.0
// for Direct3D 11, DXIL for Direct3D 12 and SPIR-V for Vulkan. They bind at
// the slots the shader contract names - storage buffers, readonly ones too,
// images after them, and the table's textures and samplers apart - so what
// they write is read back as the source says.
using System.Text;
using Fluxion.Rhi;
using Fluxion.ShaderCompiler;

static unsafe partial class Program
{
    const uint ParticleFloats = 8;           // storage.fxs's Particle: a vec3, a float and a vec4, under std430
    const uint SourceBase = 100;             // storage.fxs's readonly values start here
    const uint PictureWidth = 16;            // the texels of storage.fxs's image that a thread writes
    const uint TableTextures = 4, TableSamplers = 2;
    const uint TableReads = 2;               // table.fxs writes a texel and a sample for each texture
    const uint ChosenMaterial = 1;           // table-draw.fxs's uniform: the material at this index
    const uint FloatsPerColour = 4;
    const uint Joints = 4;                   // joints.fxs's threads, a joint each
    const uint JointWords = 20;              // joints.fxs's Joint under std430: a mat3 at 0, a bool at 48, a mat2 at 56, a float at 72
    const uint TurnWords = 12, SquashWords = 4; // a mat3's three columns 16 bytes apart, a mat2's two 8 apart
    const int VisibleWord = 12, SquashWord = 14, WeightWord = 18;

    static readonly Dictionary<string, CompiledShader> compiledShaders = [];

    static readonly byte[][] tableColours = [[White, 0, 0, White], [0, White, 0, White], [0, 0, White, White], [White, White, White, White]];

    /// <summary>A test shader compiled once to HLSL 5.0 (for a compute stage that can say it), DXIL and SPIR-V.</summary>
    static CompiledShader Compiled(string name)
    {
        if (compiledShaders.TryGetValue(name, out CompiledShader? kept)) return kept;
        string source = Encoding.UTF8.GetString(Bytes(name + ".fxs"));
        var targets = ShaderTargets.SpirvVulkan | ShaderTargets.Dxil;
        CompiledShader compiled = ShaderCompiler.Compile(source, new ShaderOptions { Targets = targets | ShaderTargets.Hlsl50 });
        if (!compiled.Ok) compiled = ShaderCompiler.Compile(source, new ShaderOptions { Targets = targets });
        if (!compiled.Ok) throw new Exception($"{name}.fxs did not compile:\n{compiled.Log}");
        return compiledShaders[name] = compiled;
    }

    static ShaderSources SourcesOf(string name)
    {
        CompiledShader compiled = Compiled(name);
        ShaderOutput hlsl = compiled[ShaderTarget.Hlsl50], spirv = compiled[ShaderTarget.SpirvVulkan], dxil = compiled[ShaderTarget.Dxil];
        return new ShaderSources
        {
            HlslCompute = hlsl.Text(ShaderStage.Compute),
            SpirvVertex = spirv.Words(ShaderStage.Vertex), SpirvFragment = spirv.Words(ShaderStage.Fragment),
            SpirvCompute = spirv.Words(ShaderStage.Compute), SpirvMesh = spirv.Words(ShaderStage.Mesh),
            DxilVertex = dxil.Bytes(ShaderStage.Vertex), DxilFragment = dxil.Bytes(ShaderStage.Fragment),
            DxilCompute = dxil.Bytes(ShaderStage.Compute), DxilMesh = dxil.Bytes(ShaderStage.Mesh),
            Label = name,
        };
    }

    static Pipeline CompiledComputePipeline(Device device, string name)
    {
        Shader shader = device.CreateShader(SourcesOf(name));
        Pipeline pipeline = device.CreateComputePipeline(shader, name);
        device.Destroy(shader);
        return pipeline;
    }

    /// <summary>The four one-texel colours of tableColours at 0 to 3, and two samplers.</summary>
    static (Bindless Table, Texture[] Textures, Sampler[] Samplers) ColourTable(Device device)
    {
        Bindless table = device.CreateBindless(TableTextures, TableSamplers, "fluxion shader colours");
        var textures = new Texture[TableTextures];
        for (uint index = 0; index < TableTextures; index++)
        {
            textures[index] = device.CreateTexture(new TextureDesc { Width = 1, Height = 1, Format = Format.Rgba8Unorm }, tableColours[index]);
            device.Put(table, index, textures[index]);
        }
        var samplers = new Sampler[TableSamplers];
        for (uint index = 0; index < TableSamplers; index++)
        {
            samplers[index] = device.CreateSampler(default);
            device.Put(table, index, samplers[index]);
        }
        return (table, textures, samplers);
    }

    static void Destroy(Device device, (Bindless Table, Texture[] Textures, Sampler[] Samplers) colours)
    {
        device.Destroy(colours.Table);
        foreach (Sampler sampler in colours.Samplers) device.Destroy(sampler);
        foreach (Texture texture in colours.Textures) device.Destroy(texture);
    }

    static bool IsColour(ReadOnlySpan<float> got, byte[] colour)
    {
        for (int channel = 0; channel < FloatsPerColour; channel++)
            if (got[channel] != colour[channel] / 255.0f) return false;
        return true;
    }

    /// <summary>
    /// storage.fxs: a struct buffer written field by field from a readonly
    /// one, counters bumped by atomics, each buffer's length, and an image,
    /// on every backend that dispatches.
    /// </summary>
    static void CompiledStorageIsWhereTheContractSays(Device device, CommandList list)
    {
        ref readonly Caps caps = ref device.Caps;
        if (caps.Limits.MaxStorageTextures == 0 || (caps.Formats[(int)Format.Rgba8Unorm].Flags & FormatFlags.Storage) == 0) return;
        Pipeline storage = CompiledComputePipeline(device, "storage");
        Span<uint> values = stackalloc uint[(int)Group];
        for (int index = 0; index < values.Length; index++) values[index] = SourceBase + (uint)index;
        GpuBuffer sources = Storage<uint>(device, values), particles = Storage(device, Group * ParticleFloats * 4);
        GpuBuffer counters = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [Bias, 0, 0, 0]);
        Texture picture = device.CreateTexture(new TextureDesc { Width = PictureWidth, Height = 1, Format = Format.Rgba8Unorm, Usage = Usage.Storage | Usage.Sampled });
        ReadOnlySpan<GpuBuffer> buffers = [sources, particles, counters];
        list.Clear();
        foreach (GpuBuffer buffer in buffers) list.Barrier(buffer, Access.Storage);
        list.Barrier(picture, Access.Storage);
        list.SetPipeline(storage);
        list.SetUniformBuffer(0, look);
        for (int slot = 0; slot < buffers.Length; slot++) list.SetStorageBuffer((uint)slot, buffers[slot]);
        list.SetStorageTexture(0, picture);
        list.Dispatch(1);
        foreach (GpuBuffer buffer in buffers) list.Barrier(buffer, Access.Read);
        list.Barrier(picture, Access.Read);
        device.Submit(list);

        var got = new float[Group * ParticleFloats];
        device.ReadBuffer(particles, 0, got.AsSpan());
        bool right = true;
        for (uint index = 0; index < Group; index++)
        {
            ReadOnlySpan<float> particle = got.AsSpan((int)(index * ParticleFloats), (int)ParticleFloats);
            right &= particle[0] == (SourceBase + index) * 3 + Bias && particle[1] == 1.0f && particle[2] == 2.0f && particle[3] == index;
            right &= particle[4] == 0.0f && particle[5] == 0.0f && particle[6] == 0.5f && particle[7] == 0.25f;
        }
        Check(right, "fluxion shader: a struct buffer written field by field, from a readonly one");
        Span<uint> counted = stackalloc uint[3];
        device.ReadBuffer(counters, 0, counted);
        Check(counted[0] == Group, "fluxion shader: an atomic counts the threads");
        Check(counted[1] == Group && counted[2] == Group, $"fluxion shader: each buffer's length (got {counted[1]} and {counted[2]}, not {Group})");
        device.ReadTexture(picture, pixels.AsSpan(0, (int)(PictureWidth * 4)));
        Check(Pixel(0, 0).SequenceEqual(tableColours[0]) && Pixel(PictureWidth - 1, 0).SequenceEqual(tableColours[0]), "fluxion shader: an image after the buffers");

        foreach (GpuBuffer buffer in buffers) device.Destroy(buffer);
        device.Destroy(look);
        device.Destroy(picture);
        device.Destroy(storage);
    }

    /// <summary>A joint's mat3 element at a column and a row, and its mat2's: small whole numbers, exact in any product.</summary>
    static float TurnAt(uint joint, int column, int row) => column * 3 + row + 1 + joint * 10;
    static float SquashAt(uint joint, int column, int row) => column * 2 + row + 1 + joint;

    /// <summary>
    /// joints.fxs: a mat3, a bool and a mat2 in a struct filled on the CPU
    /// under std430, read on the card and written back whole - a mat3 times a
    /// vector, a mat2 times itself, a bool turned over - on every backend.
    /// </summary>
    static void CompiledBuffersHoldBoolsAndSmallMatrices(Device device, CommandList list)
    {
        Pipeline joints = CompiledComputePipeline(device, "joints");
        Span<float> filled = stackalloc float[(int)(Joints * JointWords)];
        Span<uint> visible = [1, 0, 1, 7]; // a bool is whether its word is 0
        for (uint joint = 0; joint < Joints; joint++)
        {
            Span<float> words = filled.Slice((int)(joint * JointWords), (int)JointWords);
            for (int column = 0; column < 3; column++)
                for (int row = 0; row < 3; row++) words[column * 4 + row] = TurnAt(joint, column, row);
            words[VisibleWord] = BitConverter.UInt32BitsToSingle(visible[(int)joint]);
            for (int column = 0; column < 2; column++)
                for (int row = 0; row < 2; row++) words[SquashWord + column * 2 + row] = SquashAt(joint, column, row);
            words[WeightWord] = joint + 0.5f;
        }
        GpuBuffer source = Storage<float>(device, filled), moved = Storage(device, Joints * 4 * 4);
        GpuBuffer turns = Storage(device, Joints * TurnWords * 4), squashes = Storage(device, Joints * SquashWords * 4), hidden = Storage(device, Joints * 4);
        ReadOnlySpan<GpuBuffer> buffers = [source, moved, turns, squashes, hidden];
        list.Clear();
        foreach (GpuBuffer buffer in buffers) list.Barrier(buffer, Access.Storage);
        list.SetPipeline(joints);
        for (int slot = 0; slot < buffers.Length; slot++) list.SetStorageBuffer((uint)slot, buffers[slot]);
        list.Dispatch(1);
        foreach (GpuBuffer buffer in buffers) list.Barrier(buffer, Access.Read);
        device.Submit(list);

        var gotMoved = new float[Joints * 4];
        var gotTurns = new float[Joints * TurnWords];
        var gotSquashes = new float[Joints * SquashWords];
        var gotHidden = new uint[Joints];
        device.ReadBuffer(moved, 0, gotMoved.AsSpan());
        device.ReadBuffer(turns, 0, gotTurns.AsSpan());
        device.ReadBuffer(squashes, 0, gotSquashes.AsSpan());
        device.ReadBuffer(hidden, 0, gotHidden.AsSpan());
        bool rightMoved = true, rightTurns = true, rightSquashes = true, rightHidden = true;
        for (uint joint = 0; joint < Joints; joint++)
        {
            bool shown = visible[(int)joint] != 0;
            rightHidden &= gotHidden[joint] == (shown ? 0u : 1u);
            for (int row = 0; row < 3; row++)
            {
                float expected = shown ? TurnAt(joint, 0, row) + 2 * TurnAt(joint, 1, row) + 3 * TurnAt(joint, 2, row) : 0;
                rightMoved &= gotMoved[joint * 4 + row] == expected;
                for (int column = 0; column < 3; column++) rightTurns &= gotTurns[joint * TurnWords + column * 4 + row] == TurnAt(joint, column, row);
            }
            rightMoved &= gotMoved[joint * 4 + 3] == (shown ? joint + 0.5f : 0);
            for (int column = 0; column < 2; column++)
                for (int row = 0; row < 2; row++)
                {
                    float product = SquashAt(joint, 0, row) * SquashAt(joint, column, 0) + SquashAt(joint, 1, row) * SquashAt(joint, column, 1);
                    rightSquashes &= gotSquashes[joint * SquashWords + column * 2 + row] == product;
                }
        }
        Check(rightMoved, "fluxion shader: a buffer's mat3 times a vector, where its bool says so");
        Check(rightTurns, "fluxion shader: a mat3 written whole, its columns 16 bytes apart");
        Check(rightSquashes, "fluxion shader: a mat2 written whole and times itself, its columns 8 bytes apart");
        Check(rightHidden, "fluxion shader: a bool written as a word, 1 or 0");
        foreach (GpuBuffer buffer in buffers) device.Destroy(buffer);
        device.Destroy(joints);
    }

    /// <summary>table.fxs: each texture of the table read at a texel, and another sampled through one of the table's samplers.</summary>
    static void ACompiledDispatchReadsTheTable(Device device, CommandList list)
    {
        if (!Has(device, Features.Bindless)) return;
        Pipeline reads = CompiledComputePipeline(device, "table");
        var colours = ColourTable(device);
        GpuBuffer written = Storage(device, TableTextures * TableReads * FloatsPerColour * 4);
        list.Clear();
        list.Barrier(written, Access.Storage);
        list.SetPipeline(reads);
        list.SetBindless(colours.Table);
        list.SetStorageBuffer(0, written);
        list.Dispatch(1);
        list.Barrier(written, Access.Read);
        device.Submit(list);
        var got = new float[TableTextures * TableReads * FloatsPerColour];
        device.ReadBuffer(written, 0, got.AsSpan());
        bool right = true;
        for (uint index = 0; index < TableTextures; index++)
        {
            ReadOnlySpan<float> fetched = got.AsSpan((int)(index * TableReads * FloatsPerColour), (int)FloatsPerColour);
            ReadOnlySpan<float> sampled = got.AsSpan((int)((index * TableReads + 1) * FloatsPerColour), (int)FloatsPerColour);
            right &= IsColour(fetched, tableColours[index]) && IsColour(sampled, tableColours[TableTextures - 1 - index]);
        }
        Check(right, "fluxion shader: a dispatch reads the table's textures, with and without its samplers");
        device.Destroy(written);
        Destroy(device, colours);
        device.Destroy(reads);
    }

    /// <summary>table-draw.fxs: pixels coloured from the table through a material a readonly buffer holds, counting themselves.</summary>
    static void ACompiledDrawReadsTheTableThroughAMaterial(Device device, CommandList list)
    {
        if (!Has(device, Features.Bindless) || !Has(device, Features.GraphicsStorage)) return;
        Pipeline draw = DrawPipeline(device, SourcesOf("table-draw"));
        var colours = ColourTable(device);
        GpuBuffer materials = Storage<uint>(device, [0, 0, 2, 1, 3, 0]); // (picture, sampler) each
        GpuBuffer counts = Storage<uint>(device, [0, 0, 0, 0]);
        GpuBuffer look = device.CreateBuffer<uint>(BufferKind.Uniform, [ChosenMaterial, 0, 0, 0]);
        Texture texture = Target(device);
        list.Clear();
        list.Barrier(materials, Access.Storage);
        list.Barrier(counts, Access.Storage);
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(draw);
        list.SetBindless(colours.Table);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, materials);
        list.SetStorageBuffer(1, counts);
        list.Draw(3);
        list.EndPass();
        list.Barrier(materials, Access.Read);
        list.Barrier(counts, Access.Read);
        device.Submit(list);
        device.ReadTexture(texture, pixels);
        Check(Pixel(Side / 2, Side / 2).SequenceEqual(tableColours[2]), "fluxion shader: a draw picks a texture of the table through a material");
        Check(ReadWord(device, counts) == Side * Side, "fluxion shader: a draw counts its pixels");
        device.Destroy(texture);
        device.Destroy(look);
        device.Destroy(counts);
        device.Destroy(materials);
        Destroy(device, colours);
        device.Destroy(draw);
    }

    /// <summary>table-mesh.fxs: a column a workgroup, its edges from a readonly buffer, each coloured from the table by its number.</summary>
    static void CompiledMeshletsReadTheTable(Device device, CommandList list)
    {
        if (!Has(device, Features.MeshShaders) || !Has(device, Features.Bindless) || !Has(device, Features.GraphicsStorage)) return;
        Pipeline meshlets = DrawPipeline(device, SourcesOf("table-mesh"));
        var colours = ColourTable(device);
        Span<float> spans = stackalloc float[(int)Columns * 4];
        for (uint column = 0; column < Columns; column++)
        {
            spans[(int)column * 4] = (float)column / Columns * 2.0f - 1.0f;
            spans[(int)column * 4 + 1] = (float)(column + 1) / Columns * 2.0f - 1.0f;
            spans[(int)column * 4 + 2] = -1.0f;
            spans[(int)column * 4 + 3] = 1.0f;
        }
        GpuBuffer edges = Storage<float>(device, spans), counts = Storage<uint>(device, [0, 0, 0, 0]);
        Texture texture = Target(device);
        list.Clear();
        list.Barrier(edges, Access.Storage);
        list.Barrier(counts, Access.Storage);
        list.BeginPass(PassDesc.To(texture));
        list.SetPipeline(meshlets);
        list.SetBindless(colours.Table);
        list.SetStorageBuffer(0, edges);
        list.SetStorageBuffer(1, counts);
        list.DrawMesh(Columns);
        list.EndPass();
        list.Barrier(edges, Access.Read);
        list.Barrier(counts, Access.Read);
        device.Submit(list);
        device.ReadTexture(texture, pixels);
        Span<uint> counted = stackalloc uint[(int)Columns];
        device.ReadBuffer(counts, 0, counted);
        bool right = true;
        for (uint column = 0; column < Columns; column++)
            right &= Pixel(column * ColumnWidth + ColumnWidth / 2, Side / 2).SequenceEqual(tableColours[column]) && counted[(int)column] == ColumnWidth * Side;
        Check(right, "fluxion shader: meshlets coloured from the table, counting their pixels");
        device.Destroy(texture);
        device.Destroy(counts);
        device.Destroy(edges);
        Destroy(device, colours);
        device.Destroy(meshlets);
    }

    static void FluxionShaderOnThisCard(Device device, CommandList list)
    {
        CompiledStorageIsWhereTheContractSays(device, list);
        CompiledBuffersHoldBoolsAndSmallMatrices(device, list);
        ACompiledDispatchReadsTheTable(device, list);
        ACompiledDrawReadsTheTableThroughAMaterial(device, list);
        CompiledMeshletsReadTheTable(device, list);
    }
}

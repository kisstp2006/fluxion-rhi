// SPDX-License-Identifier: MIT OR Apache-2.0
// The C# layer on the device that draws nothing: the layouts the C core
// shares, formats, resources, a frame recorded as one list and the refusals;
// then, in Compute.cs, what each card does beyond drawing, and in Rays.cs, rays
// traced on Direct3D 12's software device. Run with
// `zig build test-managed`.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Fluxion.Rhi;

static partial class Program
{
    static int checks;

    static void Check(bool condition, string what)
    {
        checks++;
        if (!condition) throw new Exception("check failed: " + what);
    }

    static Result Fails(Action call)
    {
        try { call(); }
        catch (RhiException e) { return e.Result; }
        return Result.Ok;
    }

    static void Layouts()
    {
        Check(Rhi.AbiVersion == 10, "the ABI version");
        Check(Unsafe.SizeOf<NativeDevice>() == 48, "the native device");
        Check(Unsafe.SizeOf<Command>() == 48 && Unsafe.SizeOf<ColorAttachment>() == 64 && Unsafe.SizeOf<PassDesc>() == 560, "commands and passes");
        Check(Unsafe.SizeOf<Caps>() == 220 && Unsafe.SizeOf<TextureDesc>() == 80 && Unsafe.SizeOf<DeviceDesc>() == 72, "caps and descriptions");
        Check(Unsafe.SizeOf<SamplerDesc>() == 48 && Unsafe.SizeOf<SurfaceDesc>() == 48 && Unsafe.SizeOf<Timings>() == 264, "samplers, surfaces, timings");
        Check(Unsafe.SizeOf<DrawIndexedArguments>() == 20 && Unsafe.SizeOf<DispatchArguments>() == 12, "indirect arguments");
        Check(Unsafe.SizeOf<UpscaleDesc>() == 80, "an upscale's description");
        Check(Unsafe.SizeOf<OutsideTextureDesc>() == 96, "an outside texture's description");
        Check(Unsafe.SizeOf<RayRange>() == 16 && Unsafe.SizeOf<RayInstance>() == 64 && Unsafe.SizeOf<RayInfo>() == 24, "ray meshes and instances");
    }

    static void Formats()
    {
        Check(Rhi.Describe(Format.Rgba8Unorm).BlockBytes == 4 && Rhi.IsCompressed(Format.Bc7RgbaUnorm), "a format's block");
        Check(Rhi.ImageBytes(Format.Bc1RgbaUnorm, 8, 8) == 32 && Rhi.FullMipCount(256, 64) == 9, "sizes");
        Check(Rhi.SizeOf(VertexFormat.Float3) == 12, "a vertex format's size");
        Check(Rhi.Available.Contains(Backend.None), "the null backend is always there");
    }

    static void AFrame()
    {
        using var device = Device.Open(Backend.None);
        Check(device.Backend == Backend.None && device.Info.Name.Length > 0, "the device asked for");
        Surface window = device.CreateSurface(new SurfaceDesc { Width = 64, Height = 32 });
        Check(device.SizeOf(window) == (64, 32), "the surface's size");
        Shader shader = device.CreateShader(new ShaderSources { GlslVertex = "void main() {}", Label = "nothing" });
        Pipeline pipeline = device.CreatePipeline(new PipelineSetup
        {
            Shader = shader,
            Attributes = [new VertexAttribute(0, VertexFormat.Float2)],
            Buffers = [new VertexBufferLayout(8)],
            UniformBlocks = ["Look"],
            ColorFormats = [Format.Rgba8Unorm],
            Blend = BlendState.Alpha,
        });
        PipelineSetup Setup(params Format[] formats) => new() { Shader = shader, Attributes = [new VertexAttribute(0, VertexFormat.Float2)], Buffers = [new VertexBufferLayout(8)], ColorFormats = formats };
        Check(Fails(() => device.BeginBuffer(BufferKind.Vertex, 0)) == Result.InvalidArgument, "a buffer of nothing, refused as it is begun");
        Check(Fails(() => device.BeginPipeline(Setup())) == Result.InvalidArgument, "a pipeline that draws into nothing, refused as it is begun");
        PipelineInMaking making = device.BeginPipeline(Setup(Format.Rgba8Unorm));
        device.Destroy(making.Finish());
        BufferInMaking bufferMaking = device.BeginBuffer(BufferKind.Vertex, 64);
        TextureInMaking textureMaking = device.BeginTexture(new TextureDesc { Width = 8, Height = 4, Format = Format.Rgba8Unorm });
        device.Destroy(bufferMaking.Finish());
        Texture madeBeside = textureMaking.Finish();
        Check(device.InfoOf(madeBeside).Height == 4, "the shape of a texture made beside the frames");
        device.Destroy(madeBeside);
        GpuBuffer quad = device.CreateBuffer<float>(BufferKind.Vertex, [0, 0, 1, 0, 0, 1, 1, 1]);
        device.UpdateBuffer<float>(quad, 8, [2, 2]);
        Texture target = device.CreateTexture(new TextureDesc { Width = 8, Height = 8, Format = Format.Rgba8Unorm, Usage = Usage.RenderTarget | Usage.Sampled });
        Check(device.InfoOf(target).Width == 8, "a texture's shape");
        Sampler nearest = device.CreateSampler(new SamplerDesc { MinFilter = Filter.Nearest, MagFilter = Filter.Nearest });

        var list = new CommandList(4);
        for (int frame = 0; frame < 3; frame++)
        {
            list.Clear();
            list.BeginPass(PassDesc.To(window));
            list.SetPipeline(pipeline);
            list.SetViewport(new Viewport(0, 0, 64, 32));
            list.SetScissor(new Rect(0, 0, 32, 32));
            list.SetVertexBuffer(0, quad);
            list.SetTexture(0, target, nearest);
            for (int i = 0; i < 100; i++) list.Draw(4);
            list.EndPass();
            list.BeginPass(PassDesc.To(target));
            list.EndPass();
            device.Submit(list);
        }
        Check(list.Count == 109 && device.Diagnostics == "", "a frame of 109 commands goes through");
        device.Present(window);

        // A draw with nothing bound is named, and so is the command.
        list.Clear();
        list.BeginPass(PassDesc.To(window));
        list.SetPipeline(pipeline);
        list.Draw(4);
        list.EndPass();
        Check(Fails(() => device.Submit(list)) == Result.InvalidArgument && device.Diagnostics.Contains("command 2"), "a draw with nothing bound");

        // An upscale where the device has no upscaler, refused and named, from a list and one at a time.
        Check((device.Caps.Features & Features.Upscale) == 0, "no upscaler where nothing draws");
        var upscale = new UpscaleDesc { Color = target, Depth = target, Motion = target, Output = target, RenderWidth = 8, RenderHeight = 8 };
        list.Clear();
        list.Upscale(upscale);
        Check(Fails(() => device.Submit(list)) == Result.Unsupported && device.Diagnostics.Contains("no upscaler"), "an upscale without an upscaler");
        device.Begin();
        device.CmdUpscale(upscale);
        Check(Fails(() => device.Submit()) == Result.Unsupported, "an upscale without an upscaler, one at a time");

        // Ray structures where the device builds none.
        Check((device.Caps.Features & (Features.RayStructures | Features.RayQueries)) == 0, "no rays where nothing draws");
        Check(Fails(() => device.CreateRayMesh([new RayRange(0, 3)], 3)) == Result.Unsupported, "a ray mesh where there are none");
        Check(Fails(() => device.CreateRayScene(1)) == Result.Unsupported, "a ray scene where there are none");
        Action<CommandList>[] rays = [l => l.BuildRayMesh(default, quad, quad), l => l.CompactRayMesh(default), l => l.BuildRayScene(default, quad, 1), l => l.SetRayScene(default)];
        foreach (Action<CommandList> record in rays)
        {
            list.Clear();
            record(list);
            Check(Fails(() => device.Submit(list)) == Result.Unsupported, "a ray command where there are none");
        }

        // A picture of shading rates where the device takes none, and a pass that names one.
        Check((device.Caps.Features & Features.ShadingRate) == 0 && device.Caps.Limits.ShadingRateTile == 0 && !device.Caps.Limits.HasRate(ShadingRate.Shade1x1), "no shading rates where nothing draws");
        Check(Fails(() => device.CreateTexture(new TextureDesc { Width = 1, Height = 1, Format = Format.R8Uint, Usage = Usage.ShadingRate })) == Result.Unsupported, "a shading rate picture without the feature");
        PassDesc rated = PassDesc.To(target);
        rated.ShadingRate = target;
        list.Clear();
        list.BeginPass(rated);
        list.EndPass();
        Check(Fails(() => device.Submit(list)) == Result.Unsupported && device.Diagnostics.Contains("shading rate"), "a pass with a shading rate picture without the feature");

        // One at a time, too.
        device.Begin();
        device.CmdName("one at a time");
        device.CmdBeginPass(PassDesc.To(target));
        device.CmdEndPass();
        device.Submit();
        Check(device.HasPassed(default) && device.HasPassed(device.PointNow()), "what is done as it is submitted is behind");

        // Names, whole or cut between two letters, and one that says it is longer.
        static string Kept(string name)
        {
            Command c = Command.Named(name);
            return Encoding.UTF8.GetString(MemoryMarshal.AsBytes(new ReadOnlySpan<Command>(ref c)).Slice(sizeof(ulong), (int)c.Slot));
        }
        string full = string.Concat(Enumerable.Repeat("0123456789", Rhi.MaxName / 10));
        Check(Kept("") == "" && Kept("the sun's shadows") == "the sun's shadows" && Kept(full) == full && Kept(full + ".") == full, "names of one byte a letter");
        Check(Kept(full[1..] + "é") == full[1..] && Kept(full[2..] + "é.") == full[2..] + "é" && Kept(full[3..] + "\U0001F319") == full[3..], "a name is cut between letters");
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
        {
            list.Clear();
            list.Name("the sun's shadows");
        }
        Check(GC.GetAllocatedBytesForCurrentThread() == allocated, "a name allocates nothing");
        list.BeginPass(PassDesc.To(target));
        list.Name("inside a pass");
        list.EndPass();
        device.Submit(list);
        device.Begin();
        device.Record([new Command { Kind = CommandKind.Name, Slot = Rhi.MaxName + 1 }]);
        Check(Fails(() => device.Submit()) == Result.InvalidArgument && device.Diagnostics.Contains("name"), "a name longer than there is room for");

        device.Destroy(quad);
        Check(Fails(() => device.UpdateBuffer<float>(quad, 0, [1])) == Result.InvalidHandle, "a destroyed handle");
        device.Dispose();
        Check(Throws<ObjectDisposedException>(() => device.Begin()), "used after disposing");
    }

    /// <summary>What lives on a device is counted by who holds it, and no more once it is destroyed.</summary>
    static void WhatIsHeldIsCounted()
    {
        using var device = Device.Open(Backend.None);
        TextureDesc Of(Dimension dimension, uint layers, uint levels, Format format) =>
            new() { Dimension = dimension, Width = 16, Height = 8, DepthOrLayers = layers, MipLevels = levels, Format = format, Usage = Usage.Sampled };
        var brick = device.CreateTexture(Of(Dimension.D2, 1, Rhi.FullMips, Format.Rgba8Unorm), label: "picture: brick");
        device.CreateTexture(Of(Dimension.D2Array, 3, 1, Format.Rgba8Unorm), label: "picture: grass");
        device.CreateTexture(Of(Dimension.D3, 4, 2, Format.R8Unorm));
        var corners = device.CreateBuffer(BufferKind.Vertex, 100, label: "corners");
        device.CreateBuffer<float>(BufferKind.Vertex, [1, 2, 3], label: "corners");
        const ulong Brick = (16 * 8 + 8 * 4 + 4 * 2 + 2 + 1) * 4, Grass = 16 * 8 * 4 * 3, Volume = 16 * 8 * 4 + 8 * 4 * 2;
        Check(device.Held.List() is [("picture", 2, Brick + Grass), ("", 1, Volume), ("corners", 2, 112)], $"what is held, by holder: {string.Join(", ", device.Held.List())}");
        device.Destroy(brick);
        device.Destroy(corners);
        Check(device.Held.List() is [("picture", 1, Grass), ("", 1, Volume), ("corners", 1, 12)] && device.Held.Bytes == Grass + Volume + 12, "what is destroyed is counted no more");
    }

    static bool Throws<T>(Action call) where T : Exception
    {
        try { call(); }
        catch (T) { return true; }
        return false;
    }

    static int Main()
    {
        Layouts();
        Formats();
        AFrame();
        WhatIsHeldIsCounted();
        HlslIsCompiledAhead();
        RaysMeetATriangle();
        BeyondDrawingOnEachCard();
        Console.WriteLine($"Fluxion.Rhi: {checks} checks passed");
        return 0;
    }
}

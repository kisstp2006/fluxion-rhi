// SPDX-License-Identifier: BSL-1.0
// The values and layouts the C core shares, as fluxion_rhi.h has them. Every
// struct here is blittable and crosses as it is; the ones with pointers are
// filled by Device from managed arguments.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Fluxion.Rhi;

public enum Result { Ok, Unsupported, NoDevice, DeviceLost, ShaderFailed, PipelineFailed, InvalidHandle, InvalidArgument, Failed, OutOfMemory }

/// <summary>Auto only when opening: Direct3D 11 on Windows, OpenGL where hooks are given.</summary>
public enum Backend { Auto, None, Gl, Gles, D3D11, D3D12, WebGl, Vulkan, Other }

/// <summary>OpenGL's clip space (depth -1..1) or Direct3D's (0..1, Vulkan's too).</summary>
public enum Clip { Gl, D3D }

// Handles: eight bytes with a generation inside, default is none.
public readonly record struct GpuBuffer(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct Texture(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct Sampler(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct Shader(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct Pipeline(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct Surface(ulong Bits) { public bool IsNone => Bits == 0; }

public record struct Color4(float R, float G, float B, float A)
{
    public static readonly Color4 Black = new(0, 0, 0, 1);
}

// --- Formats -----------------------------------------------------------------

public enum Format
{
    None,
    R8Unorm, Rg8Unorm, Rgba8Unorm, Rgba8UnormSrgb, Bgra8Unorm, Bgra8UnormSrgb,
    R16Float, Rg16Float, Rgba16Float, R32Float, Rg32Float, Rgba32Float,
    Rgb10A2Unorm, Rg11B10Float,
    Depth16Unorm, Depth24Stencil8, Depth32Float, Depth32FloatStencil8,
    Bc1RgbaUnorm, Bc1RgbaUnormSrgb, Bc3RgbaUnorm, Bc3RgbaUnormSrgb, Bc4RUnorm, Bc5RgUnorm,
    Bc6hRgbUfloat, Bc7RgbaUnorm, Bc7RgbaUnormSrgb,
    Etc2Rgb8Unorm, Etc2Rgb8UnormSrgb, Etc2Rgba8Unorm, Etc2Rgba8UnormSrgb,
    Astc4x4Unorm, Astc4x4UnormSrgb, Astc6x6Unorm, Astc6x6UnormSrgb, Astc8x8Unorm, Astc8x8UnormSrgb,
    Count,
}

/// <summary>A format's block: one texel, or 4x4 (6x6, 8x8) compressed.</summary>
public struct FormatInfo
{
    public byte BlockBytes, BlockWidth, BlockHeight, Channels;
    public bool IsFloat, Srgb, Depth, Stencil;
}

// --- Resources ---------------------------------------------------------------

public enum BufferKind { Vertex, Index, Uniform }

internal unsafe struct BufferDesc
{
    public BufferKind Kind;
    public bool Dynamic;
    public nuint Size;
    public void* Data;
    public nuint DataSize;
    public byte* Label;
}

public enum Dimension { D2, Cube, D3, D2Array }

/// <summary>None is Sampled.</summary>
[Flags] public enum Usage : uint { None = 0, Sampled = 1, RenderTarget = 2 }

/// <summary>A texture's shape; its first data and label are CreateTexture's arguments.</summary>
public unsafe struct TextureDesc
{
    public Dimension Dimension;
    public uint Width, Height;
    /// <summary>A volume's depth, an array's layers; zero is one.</summary>
    public uint DepthOrLayers;
    /// <summary>Zero is one; <see cref="Rhi.FullMips"/> is the whole chain.</summary>
    public uint MipLevels;
    public uint Samples;
    public Format Format;
    public Usage Usage;
    internal void* Data;
    internal nuint DataSize;
    /// <summary>Zero is tightly packed.</summary>
    public nuint RowPitch;
    /// <summary>What Direct3D 12 clears fastest to.</summary>
    public Color4 ClearColor;
    internal byte* Label;
}

public struct TextureInfo
{
    public Dimension Dimension;
    public uint Width, Height, DepthOrLayers, MipLevels, Samples;
    public Format Format;
    public Usage Usage;
}

public record struct Subresource(uint Mip, uint Layer);

/// <summary>A box in one level; a zero size runs to the level's edge.</summary>
public record struct TextureRegion(uint Mip, uint X, uint Y, uint Z, uint Width, uint Height, uint Depth);

public enum Filter { Linear, Nearest }
public enum MipFilter { None, Nearest, Linear }
public enum Wrap { Clamp, Repeat, Mirror, Border }
public enum BorderColor { TransparentBlack, OpaqueBlack, OpaqueWhite }
/// <summary>Default: a sampler that does not compare, a depth test of Less.</summary>
public enum Compare { Default, Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always }

public struct SamplerDesc
{
    public Filter MinFilter, MagFilter;
    public MipFilter MipFilter;
    public Wrap WrapU, WrapV, WrapW;
    /// <summary>Zero and one are off.</summary>
    public uint MaxAnisotropy;
    public Compare Compare;
    public BorderColor Border;
    /// <summary>LodMin = LodMax = 0 is no clamp.</summary>
    public float LodMin, LodMax, LodBias;
}

// --- Shaders and pipelines ---------------------------------------------------

internal unsafe struct ShaderSourceNative { public byte* Vertex, Fragment; }
internal unsafe struct ShaderWordsNative { public uint* Vertex; public nuint VertexCount; public uint* Fragment; public nuint FragmentCount; }
internal struct ShaderDescNative
{
    public ShaderSourceNative Glsl, GlslEs, Hlsl;
    public ShaderWordsNative Spirv;
    public unsafe byte* Label;
}

public enum VertexFormat { Float, Float2, Float3, Float4, UByte4Norm, UByte4, UInt, Int }
public enum IndexFormat { U16, U32 }
public enum Topology { Triangles, TriangleStrip, Lines, LineStrip, Points }
public enum VertexStep { PerVertex, PerInstance }

public record struct VertexBufferLayout(uint Stride, VertexStep Step = VertexStep.PerVertex);
public record struct VertexAttribute(uint Location, VertexFormat Format, uint Offset = 0, uint Buffer = 0);

public enum BlendFactor { Zero, One, SrcColor, OneMinusSrcColor, SrcAlpha, OneMinusSrcAlpha, DstColor, OneMinusDstColor, DstAlpha, OneMinusDstAlpha }
public enum BlendOp { Add, Subtract, ReverseSubtract, Min, Max }

public record struct BlendState(bool Enabled, BlendFactor SrcRgb, BlendFactor DstRgb, BlendOp OpRgb, BlendFactor SrcAlpha, BlendFactor DstAlpha, BlendOp OpAlpha)
{
    public static readonly BlendState Alpha = new(true, BlendFactor.SrcAlpha, BlendFactor.OneMinusSrcAlpha, BlendOp.Add, BlendFactor.One, BlendFactor.OneMinusSrcAlpha, BlendOp.Add);
    public static readonly BlendState Premultiplied = new(true, BlendFactor.One, BlendFactor.OneMinusSrcAlpha, BlendOp.Add, BlendFactor.One, BlendFactor.OneMinusSrcAlpha, BlendOp.Add);
    public static readonly BlendState Additive = new(true, BlendFactor.SrcAlpha, BlendFactor.One, BlendOp.Add, BlendFactor.One, BlendFactor.One, BlendOp.Add);
}

public record struct DepthState(bool Test, bool Write, Compare Compare = Compare.Default, int Bias = 0, float SlopeBias = 0);

public enum Cull { None, Back, Front }
public enum FrontFace { Ccw, Cw }

[InlineArray(Rhi.MaxColorAttachments)] public struct ColorFormats { private Format first; }

internal unsafe struct PipelineDescNative
{
    public Shader Shader;
    public VertexAttribute* Attributes;
    public uint AttributeCount;
    public VertexBufferLayout* Buffers;
    public uint BufferCount;
    public Topology Topology;
    public BlendState Blend;
    public DepthState Depth;
    public Cull Cull;
    public FrontFace FrontFace;
    public byte** UniformBlocks;
    public uint UniformBlockCount;
    public byte** Textures;
    public uint TextureCount;
    public ColorFormats ColorFormats;
    public Format DepthFormat;
    public uint Samples;
    public byte* Label;
}

// --- Passes ------------------------------------------------------------------

public record struct Viewport(float X, float Y, float Width, float Height, float MinDepth = 0, float MaxDepth = 1);
public record struct Rect(int X, int Y, uint Width, uint Height);

public enum LoadOp { Clear, Keep, DontCare }

/// <summary>Into a texture or a surface, resolved into one of the two if multisampled.</summary>
public struct ColorAttachment
{
    public Texture Texture;
    public Surface Surface;
    public uint MipLevel, Layer;
    public LoadOp Load;
    public Color4 ClearColor;
    public Texture ResolveTexture;
    public Surface ResolveSurface;

    public static ColorAttachment To(Texture texture) => new() { Texture = texture, ClearColor = Color4.Black };
    public static ColorAttachment To(Surface surface) => new() { Surface = surface, ClearColor = Color4.Black };
}

public struct DepthAttachment
{
    /// <summary>None: no depth.</summary>
    public Texture Texture;
    public uint MipLevel, Layer;
    public LoadOp Load;
    public float ClearDepth;
    public byte ClearStencil;

    public static DepthAttachment To(Texture texture) => new() { Texture = texture, ClearDepth = 1 };
}

[InlineArray(Rhi.MaxColorAttachments)] public struct ColorAttachments { private ColorAttachment first; }

public struct PassDesc
{
    public uint ColorCount;
    public ColorAttachments Colors;
    public DepthAttachment Depth;

    public static PassDesc To(Texture texture)
    {
        var pass = new PassDesc { ColorCount = 1 };
        pass.Colors[0] = ColorAttachment.To(texture);
        return pass;
    }

    public static PassDesc To(Surface surface)
    {
        var pass = new PassDesc { ColorCount = 1 };
        pass.Colors[0] = ColorAttachment.To(surface);
        return pass;
    }
}

// --- Surfaces and opening a device -------------------------------------------

/// <summary>Enabled waits for the display, Disabled never, Adaptive unless late, Mailbox replaces a frame not shown.</summary>
public enum PresentMode { Enabled, Disabled, Adaptive, Mailbox }

public struct SurfaceDesc
{
    /// <summary>HWND, ANativeWindow*, X11 Window...</summary>
    public nint NativeWindow;
    /// <summary>HINSTANCE, Display*...</summary>
    public nint NativeInstance;
    /// <summary>A VkSurfaceKHR made already from <see cref="Device.VulkanInstance"/>'s instance.</summary>
    public ulong VulkanSurface;
    /// <summary>A fx_rhi_window_hooks*, kept alive by the caller.</summary>
    public nint WindowHooks;
    public uint Width, Height;
    public PresentMode PresentMode;
}

public enum HlslOptimization { Full, FastCompile }

public struct DeviceDesc
{
    public Backend Backend;
    /// <summary>A fx_rhi_gl_hooks*, kept alive by the caller while the device is open.</summary>
    public nint GlHooks;
    /// <summary>The API's validation layer, where there is one.</summary>
    public bool Debug;
    /// <summary>WARP on Direct3D, a CPU device on Vulkan.</summary>
    public bool Software;
    /// <summary>A fx_rhi_shader_cache*, kept alive by the caller while the device is open.</summary>
    public nint ShaderCache;
    public HlslOptimization HlslOptimization;
}

// --- What a device can do ----------------------------------------------------

[Flags] public enum FormatFlags : byte { None = 0, Sampled = 1, Filterable = 2, RenderTarget = 4, Blendable = 8, GenerateMips = 16 }

public struct FormatSupport
{
    public FormatFlags Flags;
    /// <summary>Bit n: 1 &lt;&lt; n samples.</summary>
    public byte SampleCounts;
    /// <summary>A bit per <see cref="Dimension"/>.</summary>
    public byte Dimensions;
    private byte reserved;
}

public struct Limits
{
    public uint MaxTexture2D, MaxTexture3D, MaxTextureCube, MaxTextureLayers;
    public uint MaxAnisotropy, MaxColorAttachments, UniformOffsetAlignment;
}

[Flags]
public enum Features : uint
{
    None = 0,
    SamplerBorder = 1,
    SamplerLodBias = 2,
    CompressedPartialBlocks = 4,
    RenderTargetOriginBottomLeft = 8,
    Timestamps = 16,
}

[InlineArray((int)Format.Count)] public struct FormatSupports { private FormatSupport first; }

public struct Caps
{
    public Limits Limits;
    public Features Features;
    public FormatSupports Formats;
}

public struct MemoryInfo { public ulong TotalKib, AvailableKib, Evictions, EvictedKib; }

[InlineArray(Rhi.MaxTimestamps)] public struct TimestampMarks { private ulong first; }

/// <summary>Nanoseconds from the first mark of a finished frame; bit n of Kept: mark n was reached.</summary>
public struct Timings
{
    public TimestampMarks Marks;
    public uint Kept;
}

#pragma warning disable CS0649 // filled by the core
internal unsafe struct InfoNative
{
    public Backend Backend;
    public byte* Renderer;
    public byte* Name;
}
#pragma warning restore CS0649

// --- Recording ---------------------------------------------------------------

public enum CommandKind : uint
{
    BeginPass, EndPass, SetPipeline, SetViewport, SetScissor, SetVertexBuffer, SetIndexBuffer,
    SetUniformBuffer, SetTexture, Draw, DrawIndexed, GenerateMips, Timestamp,
}

/// <summary>
/// One command, 48 bytes, as fx_rhi_record takes them. Slot: the vertex,
/// uniform or texture slot, an index buffer's format, a timestamp's mark, a
/// scissor's 1 (rect) or 0 (none). <see cref="CommandList"/> fills these.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 48)]
public unsafe struct Command
{
    [FieldOffset(0)] public CommandKind Kind;
    [FieldOffset(4)] public uint Slot;
    [FieldOffset(8)] public ulong Handle;
    [FieldOffset(16)] public ulong Sampler;
    [FieldOffset(24)] public uint Offset;
    [FieldOffset(28)] public uint Size;
    [FieldOffset(24)] public uint Count;
    [FieldOffset(28)] public uint Instances;
    [FieldOffset(32)] public uint First;
    [FieldOffset(36)] public int BaseVertex;
    [FieldOffset(24)] public Viewport Viewport;
    [FieldOffset(24)] public Rect Scissor;
    /// <summary>Copied by the core when recorded.</summary>
    [FieldOffset(24)] public PassDesc* Pass;
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// The values and layouts the C core shares, as fluxion_rhi.h has them. Every
// struct here is blittable and crosses as it is; the ones with pointers are
// filled by Device from managed arguments.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Unicode;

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
public readonly record struct Bindless(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct RayMesh(ulong Bits) { public bool IsNone => Bits == 0; }
public readonly record struct RayScene(ulong Bits) { public bool IsNone => Bits == 0; }

/// <summary>A point in a queue's work: its queue in the top byte, the queue's value below. None waits for nothing.</summary>
public readonly record struct Fence(ulong Bits) { public bool IsNone => Bits == 0; }

/// <summary>How far a device was given work, on each queue: <see cref="Device.PointNow"/>. The default one is always passed.</summary>
public readonly record struct WorkPoint(ulong Graphics, ulong Compute);

/// <summary>A buffer's bytes on their way back to the CPU, from <see cref="Device.ReadBufferLater"/>.</summary>
public readonly record struct Readback(ulong Bits) { public bool IsNone => Bits == 0; }

/// <summary>A number that grows, which two programs see: <see cref="Device.CreateSharedFence()"/>.</summary>
public readonly record struct SharedFence(ulong Bits) { public bool IsNone => Bits == 0; }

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
    /// <summary>Read with Load or written by shaders; never filtered, blended or drawn into.</summary>
    R8Uint,
    Count,
}

/// <summary>A format's block: one texel, or 4x4 (6x6, 8x8) compressed.</summary>
public struct FormatInfo
{
    public byte BlockBytes, BlockWidth, BlockHeight, Channels;
    public bool IsFloat, Srgb, Depth, Stencil;
}

// --- Resources ---------------------------------------------------------------

public enum BufferKind { Vertex, Index, Uniform, Storage }

/// <summary>What else a buffer is, besides its kind: written by shaders, read as indirect arguments, built from into ray meshes and scenes.</summary>
[Flags] public enum BufferUsage : uint { None = 0, Storage = 1, Indirect = 2, Rays = 4 }

internal unsafe struct BufferDesc
{
    public BufferKind Kind;
    public BufferUsage Usage;
    public bool Dynamic;
    public nuint Size;
    public void* Data;
    public nuint DataSize;
    public byte* Label;
}

public enum Dimension { D2, Cube, D3, D2Array }

/// <summary>None is Sampled. Storage: shaders write it, a level at a time, where the format's support says so.
/// ShadingRate: a pass's <see cref="PassDesc.ShadingRate"/>, with <see cref="Features.ShadingRate"/>; R8Uint, D2, one
/// level, one sample.</summary>
[Flags] public enum Usage : uint { None = 0, Sampled = 1, RenderTarget = 2, Storage = 4, ShadingRate = 8 }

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

/// <summary>What an image made outside the device is in between the device's submits: the state it arrives in, and the
/// state every submit that touched it leaves it in, whatever barriers moved it to on the way. One not
/// <see cref="OutsideState.Sampled"/> is drawn into and copied, never sampled.</summary>
public enum OutsideState { RenderTarget, DepthWrite, Sampled }

/// <summary>An image made outside the device, such as an XR runtime's swapchain image, for <see cref="Device.Wrap"/>.</summary>
public struct OutsideTextureDesc
{
    /// <summary>An ID3D11Texture2D*, an ID3D12Resource* or a VkImage, made on the same device.</summary>
    public nint Image;
    /// <summary>D2 or D2Array, one level, no data; usage no more than the image was made with, zero for the one the
    /// state implies. Shader views are made only for a usage with <see cref="Usage.Sampled"/>.</summary>
    public TextureDesc Texture;
    public OutsideState State;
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

internal unsafe struct ShaderSourceNative { public byte* Vertex, Fragment, Compute, Task, Mesh; }

internal unsafe struct ShaderWordsNative
{
    public uint* Vertex; public nuint VertexCount;
    public uint* Fragment; public nuint FragmentCount;
    public uint* Compute; public nuint ComputeCount;
    public uint* Task; public nuint TaskCount;
    public uint* Mesh; public nuint MeshCount;
}

internal unsafe struct ShaderBytesNative
{
    public byte* Vertex; public nuint VertexSize;
    public byte* Fragment; public nuint FragmentSize;
    public byte* Compute; public nuint ComputeSize;
    public byte* Task; public nuint TaskSize;
    public byte* Mesh; public nuint MeshSize;
}

internal struct ShaderDescNative
{
    public ShaderSourceNative Glsl, GlslEs, Hlsl;
    public ShaderWordsNative Spirv;
    public ShaderBytesNative Dxil;
    public unsafe byte* Label;
    public HlslOptimization HlslOptimization;
}

internal unsafe struct ComputePipelineDescNative
{
    public Shader Shader;
    public byte* Label;
}

internal unsafe struct BindlessDescNative
{
    public uint Textures, Samplers;
    public byte* Label;
}

// --- Rays --------------------------------------------------------------------

/// <summary>A run of a ray mesh's indices, three a triangle, FirstVertex added to each: solid, or cut out, where a
/// shader decides on every triangle met.</summary>
public record struct RayRange(uint FirstIndex, uint IndexCount, uint FirstVertex = 0, bool CutOut = false);

/// <summary>Refittable when its vertices moved, FastBuild built faster and traced slower, Compactable into less
/// memory. A scene's are FastBuild or None.</summary>
[Flags] public enum RayFlags : uint { None = 0, Refittable = 1, FastBuild = 2, Compactable = 4 }

/// <summary>From nothing, or refitted: the triangles it was built with moved to where their vertices are now.</summary>
public enum RayBuild { Build, Refit }

internal unsafe struct RayMeshDescNative
{
    public RayRange* Ranges;
    public uint RangeCount, VertexStride, VertexCount;
    public IndexFormat IndexFormat;
    public RayFlags Flags;
    public byte* Label;
}

internal unsafe struct RaySceneDescNative
{
    public uint Capacity;
    public RayFlags Flags;
    public byte* Label;
}

/// <summary>What an instance changes of its mesh: sides no ray culls, the counter-clockwise side the front, every range solid or cut out.</summary>
[Flags] public enum RayInstanceFlags : byte { None = 0, BothSides = 1, FrontCcw = 2, Solid = 4, CutOut = 8 }

/// <summary>One instance in the buffer a ray scene is built from, 64 bytes; a shader may write it too.</summary>
public struct RayInstance
{
    /// <summary>Mesh to scene: three rows, a row's W its place.</summary>
    public Vector4 X, Y, Z;
    private uint numberAndMask, offsetAndFlags;
    /// <summary>A <see cref="RayInfo.Address"/>; zero is no mesh, never met.</summary>
    public ulong Mesh;

    private const int HighShift = 24;
    private const uint LowBits = (1u << HighShift) - 1;

    /// <summary>The caller's own, read at a hit: 24 bits.</summary>
    public uint Number { readonly get => numberAndMask & LowBits; set => numberAndMask = numberAndMask & ~LowBits | value & LowBits; }
    /// <summary>Met by a ray whose mask shares a bit; zero is never met.</summary>
    public byte Mask { readonly get => (byte)(numberAndMask >> HighShift); set => numberAndMask = numberAndMask & LowBits | (uint)value << HighShift; }
    public RayInstanceFlags Flags
    {
        readonly get => (RayInstanceFlags)(offsetAndFlags >> HighShift);
        set => offsetAndFlags = offsetAndFlags & LowBits | (uint)value << HighShift;
    }
}

/// <summary>A ray mesh or scene as it is now: its address on the GPU, which an instance's Mesh is, and its bytes.
/// CompactedBytes is what a compactable mesh would take: zero until the GPU has said, Bytes once compacted.</summary>
public record struct RayInfo(ulong Address, ulong Bytes, ulong CompactedBytes);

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

/// <summary>What an upscale is told beside its textures.</summary>
[Flags]
public enum UpscaleFlags : uint
{
    None = 0,
    /// <summary>Colour is linear light past one.</summary>
    Hdr = 1,
    /// <summary>The near plane's depth is one.</summary>
    DepthReversed = 2,
    /// <summary>And there is no far plane.</summary>
    DepthInfinite = 4,
    /// <summary>The frames before are dropped: a cut.</summary>
    Reset = 8,
}

/// <summary>
/// A frame drawn smaller made into a larger one from it and the frames before, by AMD FidelityFX Super Resolution
/// 3.1. Colour, depth and motion are sampled textures in Read, as large as the drawn frame or larger; the output is a
/// storage texture in Storage. Motion's first two channels times MotionScale are, in the drawn frame's pixels, the
/// way from where a pixel is to where it was a frame before; the jitter is the projection's offset this frame, in
/// the drawn frame's pixels; both run x to the right and y down.
/// </summary>
public struct UpscaleDesc
{
    public Texture Color, Depth, Motion, Output;
    public uint RenderWidth, RenderHeight;
    public float JitterX, JitterY;
    public float MotionScaleX, MotionScaleY;
    /// <summary>0 (none) to 1.</summary>
    public float Sharpness;
    public float FrameSeconds;
    /// <summary>In metres, and the vertical field of view in radians.</summary>
    public float NearPlane, FarPlane, VerticalFov;
    public UpscaleFlags Flags;
}

/// <summary>How many pixels, width by height, one run of the fragment shader colours: a texel of a shading rate
/// picture, as the APIs read it. <see cref="Limits.HasRate"/> says which a device has.</summary>
public enum ShadingRate : byte
{
    Shade1x1 = 0, Shade1x2 = 1,
    Shade2x1 = 4, Shade2x2 = 5, Shade2x4 = 6,
    Shade4x2 = 9, Shade4x4 = 10,
}

public struct PassDesc
{
    public uint ColorCount;
    public ColorAttachments Colors;
    public DepthAttachment Depth;
    /// <summary>
    /// None: every pixel is shaded. Otherwise a <see cref="Usage.ShadingRate"/> texture, in Read, with a
    /// <see cref="Rhi.ShadingRate"/> for every tile of <see cref="Limits.ShadingRateTile"/> pixels a side of the target;
    /// it alone sets the rate of the pass's draws, and only of this pass's. Depth and coverage stay a pixel's own; a
    /// multisampled target may be shaded finer than the picture says, and its depth differ in the last bits from
    /// that of a pass with none. A discard throws away all the pixels its run of the shader colours, and a depth the
    /// shader writes is either all of theirs or turns the coarse rates off, as the card has it.
    /// </summary>
    public Texture ShadingRate;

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

/// <summary>sRGB in eight bits; scRGB linear in half floats; HDR10 PQ-encoded in ten bits.</summary>
public enum ColorSpace { Srgb, ScRgb, Hdr10 }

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
    /// <summary>One <see cref="Device.ColorSpacesOf"/> has, with <see cref="Features.Hdr"/>.</summary>
    public ColorSpace ColorSpace;
}

public enum HlslOptimization { Full, FastCompile }

/// <summary>What Direct3D 11 compiles each HLSL stage for, as <see cref="Rhi.PrecompileHlsl"/> takes it.</summary>
public static class HlslTarget
{
    public const string Vertex = "vs_5_0", Fragment = "ps_5_0", Compute = "cs_5_0";
}

/// <summary>Which card where there are two: the fastest, or the one that uses least power.</summary>
public enum Adapter { HighPerformance, LowPower }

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
    public Adapter Adapter;
    /// <summary>The card by its LUID (LowPart in the low 32 bits), as an XR runtime names it; it wins over <see cref="Adapter"/>. Zero: by adapter.</summary>
    public ulong AdapterLuid;
    /// <summary>A fx_rhi_vulkan_hooks*, kept alive by the caller while the device opens: Vulkan's instance and device made by an XR runtime, on the card it names. With them the device picks no card itself. Zero: the device's own.</summary>
    public nint VulkanHooks;
    /// <summary>A fx_rhi_teller*, copied as the device opens; <see cref="Device.Open(DeviceDesc, Action{string})"/> takes an action in its place.</summary>
    public nint Teller;
    /// <summary>Only shaders and pipelines are made on it, as to have the driver compile them beside the device that draws, and nothing else is asked of it. On Direct3D 12 it opens in a moment, without queues and memory; elsewhere it is a device like any other.</summary>
    public bool CompilesOnly;
}

/// <summary>What a device is made of, for a library that shares it: borrowed, good until the device is disposed.</summary>
public struct NativeDevice
{
    /// <summary>An ID3D11Device*, ID3D12Device* or VkDevice.</summary>
    public nint Device;
    /// <summary>An ID3D12CommandQueue* or VkQueue, the one the device draws on; 0 on Direct3D 11.</summary>
    public nint Queue;
    /// <summary>A VkInstance; 0 on Direct3D.</summary>
    public nint Instance;
    /// <summary>A VkPhysicalDevice; 0 on Direct3D.</summary>
    public nint PhysicalDevice;
    public uint QueueFamily;
    public uint QueueIndex;
    /// <summary>Zero where the API has none (a Vulkan device without a valid deviceLUID).</summary>
    public ulong AdapterLuid;
}

// --- What a device can do ----------------------------------------------------

[Flags] public enum FormatFlags : byte { None = 0, Sampled = 1, Filterable = 2, RenderTarget = 4, Blendable = 8, GenerateMips = 16, Storage = 32 }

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
    public uint StorageOffsetAlignment;
    /// <summary>Slots, in compute and, with <see cref="Features.GraphicsStorage"/>, drawing.</summary>
    public uint MaxStorageBuffers, MaxStorageTextures;
    /// <summary>Workgroups along each axis of a dispatch or mesh draw.</summary>
    public uint MaxDispatch;
    public uint MaxBindlessTextures, MaxBindlessSamplers;
    /// <summary>The side, in pixels, of what one texel of a shading rate picture covers; 0 without <see cref="Features.ShadingRate"/>.</summary>
    public uint ShadingRateTile;
    /// <summary>Bit 1 &lt;&lt; <see cref="ShadingRate"/> for each rate the device has.</summary>
    public uint ShadingRates;

    public readonly bool HasRate(ShadingRate rate) => (ShadingRates >> (int)rate & 1) != 0;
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
    /// <summary>Compute pipelines, dispatches, storage buffers and textures with atomics, barriers, ReadBuffer.</summary>
    Compute = 32,
    /// <summary>Storage in vertex and pixel shaders too.</summary>
    GraphicsStorage = 64,
    /// <summary>Draws and dispatches whose arguments a buffer holds.</summary>
    Indirect = 128,
    /// <summary>Indirect draws as many as a buffer counts.</summary>
    IndirectCount = 256,
    MeshShaders = 512,
    Bindless = 1024,
    /// <summary>The compute queue, which dispatches beside drawing, and fences.</summary>
    AsyncCompute = 2048,
    /// <summary>Pipelines kept through the shader cache, as the driver builds them.</summary>
    PipelineCache = 4096,
    /// <summary>Surfaces in scRGB or HDR10 where the display takes them.</summary>
    Hdr = 8192,
    /// <summary><see cref="CommandList.Upscale"/>: Direct3D 12 and Vulkan on Windows, with AMD's library beside this one.</summary>
    Upscale = 16384,
    /// <summary>Ray meshes and scenes built, refitted and compacted, on Direct3D 12 and Vulkan...</summary>
    RayStructures = 32768,
    /// <summary>...and traced from compute and pixel shaders, on Direct3D 12, as t0 of space 2 in HLSL.</summary>
    RayQueries = 65536,
    /// <summary><see cref="PassDesc.ShadingRate"/>: Direct3D 12 with variable shading rate tier 2.</summary>
    ShadingRate = 131072,
    /// <summary><see cref="Device.OpenShared"/> and <see cref="Device.OpenSharedFence"/>: Direct3D 11.4 and 12, and Vulkan where
    /// the driver takes Direct3D 12's, all on Windows.</summary>
    OpensShared = 262144,
    /// <summary><see cref="Device.CreateShared"/> and <see cref="Device.CreateSharedFence()"/>: Direct3D 12.</summary>
    MakesShared = 524288,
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

/// <summary>Nanoseconds from the first mark of a finished frame; bit n of Kept: mark n was reached. The card answers a few frames late:
/// FramesSince is how many with marks came after this one until it was asked for.</summary>
public struct Timings
{
    public TimestampMarks Marks;
    public uint Kept;
    public uint FramesSince;
}

#pragma warning disable CS0649 // filled by the core
internal unsafe struct InfoNative
{
    public Backend Backend;
    public byte* Renderer;
    public byte* Name;
}
#pragma warning restore CS0649

internal unsafe struct TellerNative
{
    public void* Context;
    public delegate* unmanaged[Cdecl]<void*, byte*, void> Tell;
}

// --- Recording ---------------------------------------------------------------

public enum CommandKind : uint
{
    BeginPass, EndPass, SetPipeline, SetViewport, SetScissor, SetVertexBuffer, SetIndexBuffer,
    SetUniformBuffer, SetTexture, Draw, DrawIndexed, GenerateMips, Timestamp,
    SetStorageBuffer, SetStorageTexture, SetBindless, Dispatch, DispatchIndirect, DrawIndirect, DrawIndexedIndirect,
    DrawMesh, DrawMeshIndirect, Barrier, Upscale,
    BuildRayMesh, CompactRayMesh, BuildRayScene, SetRayScene, Name,
}

/// <summary>
/// What a resource shaders write is open to: Read by draws, dispatches, copies
/// and indirect arguments, or Storage, bound for shaders to write. Every such
/// resource starts in Read.
/// </summary>
public enum Access : uint { Read, Storage }

/// <summary>What a barrier's handle is: a buffer, a texture, or nothing (every storage write so far).</summary>
public enum BarrierOf : uint { Buffer, Texture, All }

/// <summary>Where a list goes: the queue that draws, or one that dispatches beside it.</summary>
public enum Queue { Graphics, Compute }

// The arguments an indirect command reads from its buffer, each four bytes.
public record struct DrawArguments(uint VertexCount, uint InstanceCount, uint FirstVertex, uint FirstInstance);
public record struct DrawIndexedArguments(uint IndexCount, uint InstanceCount, uint FirstIndex, int BaseVertex, uint FirstInstance);
public record struct DispatchArguments(uint X, uint Y, uint Z);

/// <summary>
/// One command, 48 bytes, as fx_rhi_record takes them. Slot: the vertex,
/// uniform, texture or storage slot, an index buffer's format, a timestamp's
/// mark, a scissor's 1 (rect) or 0 (none), a barrier's <see cref="BarrierOf"/>,
/// a ray mesh's <see cref="RayBuild"/>, a name's bytes, which are from Handle on.
/// A storage slot nothing was bound to reads zeros and writes nowhere, and a
/// uniform slot reads zeros; a ray scene a shader reads has to be bound, or a
/// card may stop.
/// <see cref="CommandList"/> fills these.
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
    /// <summary>A dispatch's or mesh draw's workgroups.</summary>
    [FieldOffset(24)] public uint X;
    [FieldOffset(28)] public uint Y;
    [FieldOffset(32)] public uint Z;
    /// <summary>An indirect command's: Offset is where its first arguments are.</summary>
    [FieldOffset(28)] public uint DrawCount;
    [FieldOffset(32)] public uint Stride;
    [FieldOffset(36)] public uint CountOffset;
    [FieldOffset(40)] public ulong CountBuffer;
    /// <summary>A storage texture's level.</summary>
    [FieldOffset(24)] public uint Mip;
    /// <summary>A barrier's access after it; Before is the core's.</summary>
    [FieldOffset(24)] public Access After;
    [FieldOffset(28)] public Access Before;
    /// <summary>A ray mesh's build: Offset is where its vertices are in the buffer in Sampler, as a ray scene's Offset is of its instances.</summary>
    [FieldOffset(28)] public uint IndexOffset;
    [FieldOffset(32)] public ulong IndexBuffer;
    [FieldOffset(28)] public uint InstanceCount;
    [FieldOffset(24)] public Viewport Viewport;
    [FieldOffset(24)] public Rect Scissor;
    /// <summary>Copied by the core when recorded.</summary>
    [FieldOffset(24)] public PassDesc* Pass;
    /// <summary>Copied by the core when recorded.</summary>
    [FieldOffset(24)] public UpscaleDesc* Upscale;

    /// <summary>What <see cref="CommandList.Name"/> pushes.</summary>
    public static Command Named(ReadOnlySpan<char> name)
    {
        Command c = new() { Kind = CommandKind.Name };
        Utf8.FromUtf16(name, new Span<byte>(&c.Handle, Rhi.MaxName), out _, out int size); // which ends with the last whole letter there is room for
        c.Slot = (uint)size;
        return c;
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// What is the library's rather than a device's: its constants, the backends
// this build has, and what formats measure.
namespace Fluxion.Rhi;

public static unsafe class Rhi
{
    public const int MaxColorAttachments = 8;
    public const int MaxVertexBuffers = 32;
    public const int MaxTextureSlots = 16;
    public const int MaxStorageBuffers = 8;
    public const int MaxStorageTextures = 4;
    public const int MaxTimestamps = 32;
    /// <summary>The most of a uniform buffer one binding covers.</summary>
    public const uint MaxUniformRange = 65536;
    /// <summary>MipLevels: every level down to one texel.</summary>
    public const uint FullMips = 0xFFFF_FFFF;

    /// <summary>The bytes of UTF-8 a <see cref="CommandList.Name"/> keeps.</summary>
    public const int MaxName = 40;

    /// <summary>The C core's ABI version: 9 for this layer.</summary>
    public static uint AbiVersion => Native.fx_rhi_abi_version();

    /// <summary>The backends this build can open, None among them.</summary>
    public static ReadOnlySpan<Backend> Available
    {
        get
        {
            nuint count;
            Backend* all = Native.fx_rhi_available(&count);
            return new ReadOnlySpan<Backend>(all, (int)count);
        }
    }

    public static bool VulkanLoaderAvailable => Native.fx_rhi_vulkan_loader_available();

    /// <summary>An HLSL stage compiled into <paramref name="cache"/> (a fx_rhi_shader_cache*) ahead of the device that
    /// makes it: as Direct3D 11 and 12 compile <paramref name="source"/> for <paramref name="target"/> (one of
    /// <see cref="HlslTarget"/>'s) with <paramref name="optimization"/>, kept under the key they look it up by; one there
    /// already is left. It needs no device and several threads may call it at once, so a start with no cache compiles
    /// what it will draw on every core; the cache's hooks are then called from those threads. Unsupported where there
    /// is no HLSL compiler; ShaderFailed for a stage that does not compile, which the device says again, with the
    /// compiler's words, when it makes the shader.</summary>
    public static Result PrecompileHlsl(nint cache, string target, string source, HlslOptimization optimization = HlslOptimization.Full)
    {
        using var arena = new Utf8Arena();
        return Native.fx_rhi_hlsl_precompile((void*)cache, optimization, arena.Add(target), arena.Add(source));
    }

    public static ref readonly FormatInfo Describe(Format format) => ref *Native.fx_rhi_format_describe(format);
    public static bool IsCompressed(Format format) => Native.fx_rhi_format_is_compressed(format);
    /// <summary>Bytes in one row (of blocks) width texels wide.</summary>
    public static nuint RowBytes(Format format, uint width) => Native.fx_rhi_format_row_bytes(format, width);
    /// <summary>Rows (of blocks) in height texels.</summary>
    public static uint RowCount(Format format, uint height) => Native.fx_rhi_format_row_count(format, height);
    public static nuint ImageBytes(Format format, uint width, uint height) => Native.fx_rhi_format_image_bytes(format, width, height);
    /// <summary>A level's size: max(1, size >> level).</summary>
    public static uint MipExtent(uint size, uint level) => Native.fx_rhi_mip_extent(size, level);
    /// <summary>The levels a size has, to 1x1x1.</summary>
    public static uint FullMipCount(uint width, uint height, uint depth = 1) => Native.fx_rhi_full_mip_count(width, height, depth);
    public static uint SizeOf(VertexFormat format) => Native.fx_rhi_vertex_format_size(format);
}

/// <summary>A call the device refused; Diagnostics says why, where it knows.</summary>
public sealed class RhiException(Result result, string diagnostics)
    : Exception(diagnostics.Length > 0 ? $"fluxion rhi: {result}: {diagnostics}" : result == Result.DeviceLost ? $"fluxion rhi: {result}: the graphics card stopped" : $"fluxion rhi: {result}")
{
    public Result Result { get; } = result;
    public string Diagnostics { get; } = diagnostics;
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// What a shader and a pipeline are made from, as managed values: strings,
// arrays and spans, laid out for the core only for the one create call.
namespace Fluxion.Rhi;

/// <summary>The stages in every language a program has them in; each backend takes its own.</summary>
public sealed class ShaderSources
{
    public string? GlslVertex { get; init; }
    public string? GlslFragment { get; init; }
    public string? GlslEsVertex { get; init; }
    public string? GlslEsFragment { get; init; }
    public string? HlslVertex { get; init; }
    public string? HlslFragment { get; init; }
    public string? HlslCompute { get; init; }
    public uint[]? SpirvVertex { get; init; }
    public uint[]? SpirvFragment { get; init; }
    public uint[]? SpirvCompute { get; init; }
    public uint[]? SpirvTask { get; init; }
    public uint[]? SpirvMesh { get; init; }
    /// <summary>Compiled already, for Direct3D 12: task and mesh stages need it.</summary>
    public byte[]? DxilVertex { get; init; }
    public byte[]? DxilFragment { get; init; }
    public byte[]? DxilCompute { get; init; }
    public byte[]? DxilTask { get; init; }
    public byte[]? DxilMesh { get; init; }
    public string? Label { get; init; }
    /// <summary>This shader's HLSL compiled so whatever the device was opened for: quickly, to draw with until the
    /// optimised one is compiled beside it (<see cref="Device.PrecompileHlsl"/>).</summary>
    public HlslOptimization HlslOptimization { get; init; }
}

public sealed class PipelineSetup
{
    public required Shader Shader { get; init; }
    public VertexAttribute[] Attributes { get; init; } = [];
    public VertexBufferLayout[] Buffers { get; init; } = [];
    public Topology Topology { get; init; }
    public BlendState Blend { get; init; }
    public DepthState Depth { get; init; }
    public Cull Cull { get; init; }
    public FrontFace FrontFace { get; init; }
    /// <summary>Uniform block names in slot order, for the backends that bind by name.</summary>
    public string[] UniformBlocks { get; init; } = [];
    /// <summary>Texture names in slot order, for the backends that bind by name.</summary>
    public string[] Textures { get; init; } = [];
    /// <summary>The pass's colour formats in order.</summary>
    public Format[] ColorFormats { get; init; } = [];
    public Format DepthFormat { get; init; }
    /// <summary>Zero is one.</summary>
    public uint Samples { get; init; }
    public string? Label { get; init; }
}

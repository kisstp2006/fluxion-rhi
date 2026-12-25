// SPDX-License-Identifier: MIT OR Apache-2.0
// What the textures and buffers alive on a device take, counted as they are made and destroyed.
namespace Fluxion.Rhi;

/// <summary>The textures and buffers of one holder: how many are alive, and their bytes as their sizes and formats say.
/// What a driver adds to line them up is not in it.</summary>
/// <param name="Holder">A label up to its first <see cref="HeldMemory.OwnName"/>, so that <c>3D picture: brick.png</c> and
/// <c>3D picture: grass.png</c> are one holder's; "" for those without a label.</param>
public readonly record struct HeldResources(string Holder, int Count, ulong Bytes);

/// <summary>Counts the textures and buffers of a device by who holds them.</summary>
public sealed class HeldMemory
{
    /// <summary>What stands in a label between the holder and the one thing's own name.</summary>
    public const string OwnName = ": ";

    private readonly Dictionary<Texture, (string Label, ulong Bytes)> _textures = [];
    private readonly Dictionary<GpuBuffer, (string Label, ulong Bytes)> _buffers = [];

    internal void Add(Texture texture, in TextureDesc desc, string? label) => _textures[texture] = (label ?? "", BytesOf(desc));
    internal void Add(GpuBuffer buffer, nuint bytes, string? label) => _buffers[buffer] = (label ?? "", bytes);
    internal void Remove(Texture texture) => _textures.Remove(texture);
    internal void Remove(GpuBuffer buffer) => _buffers.Remove(buffer);

    /// <summary>The bytes of all of them.</summary>
    public ulong Bytes
    {
        get
        {
            ulong bytes = 0;
            foreach (var (_, held) in _textures) bytes += held.Bytes;
            foreach (var (_, held) in _buffers) bytes += held.Bytes;
            return bytes;
        }
    }

    /// <summary>What each holder has, who has the most first.</summary>
    public List<HeldResources> List()
    {
        var holders = new Dictionary<string, HeldResources>(StringComparer.Ordinal);
        foreach (var (label, bytes) in _textures.Values.Concat(_buffers.Values))
        {
            var holder = label.IndexOf(OwnName, StringComparison.Ordinal) is var end and >= 0 ? label[..end] : label;
            holders.TryGetValue(holder, out var held);
            holders[holder] = new HeldResources(holder, held.Count + 1, held.Bytes + bytes);
        }
        return [.. holders.Values.OrderByDescending(held => held.Bytes).ThenBy(held => held.Holder, StringComparer.Ordinal)];
    }

    /// <summary>The bytes of every level, layer and sample of a texture.</summary>
    private static ulong BytesOf(in TextureDesc desc)
    {
        const uint Faces = 6;
        var isVolume = desc.Dimension == Dimension.D3;
        var (depth, layers) = isVolume ? (Math.Max(desc.DepthOrLayers, 1), 1u) : (1u, Math.Max(desc.DepthOrLayers, 1) * (desc.Dimension == Dimension.Cube ? Faces : 1));
        var levels = desc.MipLevels == Rhi.FullMips ? Rhi.FullMipCount(desc.Width, desc.Height, depth) : Math.Max(desc.MipLevels, 1);
        ulong bytes = 0;
        for (var level = 0u; level < levels; level++)
            bytes += (ulong)Rhi.ImageBytes(desc.Format, Rhi.MipExtent(desc.Width, level), Rhi.MipExtent(desc.Height, level)) * Rhi.MipExtent(depth, level);
        return bytes * layers * Math.Max(desc.Samples, 1);
    }
}

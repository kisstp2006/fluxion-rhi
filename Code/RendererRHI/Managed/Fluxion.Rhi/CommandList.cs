// SPDX-License-Identifier: BSL-1.0
// A frame's commands gathered in managed memory and handed to the core in one
// call: no transition per draw, and no allocation once it has grown to fit.
namespace Fluxion.Rhi;

public sealed unsafe class CommandList(int capacity = 256)
{
    private Command[] commands = new Command[Math.Max(capacity, 16)];
    private int count;
    // A begin_pass points at its pass only while recorded: the arrays move.
    private PassDesc[] passes = new PassDesc[4];
    private int[] passAt = new int[4];
    private int passCount;

    public int Count => count;

    /// <summary>Empties the list, keeping its room.</summary>
    public void Clear() => count = passCount = 0;

    private ref Command Push(CommandKind kind, uint slot = 0)
    {
        if (count == commands.Length) Array.Resize(ref commands, count * 2);
        ref Command c = ref commands[count++];
        c = default;
        c.Kind = kind;
        c.Slot = slot;
        return ref c;
    }

    public void BeginPass(in PassDesc pass)
    {
        if (passCount == passes.Length)
        {
            Array.Resize(ref passes, passCount * 2);
            Array.Resize(ref passAt, passCount * 2);
        }
        passes[passCount] = pass;
        passAt[passCount++] = count;
        Push(CommandKind.BeginPass);
    }

    public void EndPass() => Push(CommandKind.EndPass);
    public void SetPipeline(Pipeline pipeline) => Push(CommandKind.SetPipeline).Handle = pipeline.Bits;
    public void SetViewport(in Viewport viewport) => Push(CommandKind.SetViewport).Viewport = viewport;
    public void SetScissor(in Rect rect) => Push(CommandKind.SetScissor, 1).Scissor = rect;
    public void NoScissor() => Push(CommandKind.SetScissor);

    public void SetVertexBuffer(uint slot, GpuBuffer buffer, uint offset = 0)
    {
        ref Command c = ref Push(CommandKind.SetVertexBuffer, slot);
        c.Handle = buffer.Bits;
        c.Offset = offset;
    }

    public void SetIndexBuffer(GpuBuffer buffer, IndexFormat format = IndexFormat.U16) => Push(CommandKind.SetIndexBuffer, (uint)format).Handle = buffer.Bits;

    /// <summary>offset = size = 0: the whole buffer.</summary>
    public void SetUniformBuffer(uint slot, GpuBuffer buffer, uint offset = 0, uint size = 0)
    {
        ref Command c = ref Push(CommandKind.SetUniformBuffer, slot);
        c.Handle = buffer.Bits;
        c.Offset = offset;
        c.Size = size;
    }

    public void SetTexture(uint slot, Texture texture, Sampler sampler)
    {
        ref Command c = ref Push(CommandKind.SetTexture, slot);
        c.Handle = texture.Bits;
        c.Sampler = sampler.Bits;
    }

    public void Draw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0)
    {
        ref Command c = ref Push(CommandKind.Draw);
        c.Count = vertexCount;
        c.Instances = instanceCount;
        c.First = firstVertex;
    }

    public void DrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0)
    {
        ref Command c = ref Push(CommandKind.DrawIndexed);
        c.Count = indexCount;
        c.Instances = instanceCount;
        c.First = firstIndex;
        c.BaseVertex = baseVertex;
    }

    /// <summary>Outside a pass, on a texture whose format can.</summary>
    public void GenerateMips(Texture texture) => Push(CommandKind.GenerateMips).Handle = texture.Bits;
    /// <summary>Outside a pass; read back with <see cref="Device.TryGetTimings"/>.</summary>
    public void Timestamp(uint mark) => Push(CommandKind.Timestamp, mark);

    internal void RecordInto(void* device)
    {
        fixed (Command* c = commands)
        fixed (PassDesc* p = passes)
        {
            for (int i = 0; i < passCount; i++) c[passAt[i]].Pass = p + i;
            Native.fx_rhi_record(device, c, (nuint)count);
        }
    }
}

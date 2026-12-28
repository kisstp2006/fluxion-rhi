// SPDX-License-Identifier: MIT OR Apache-2.0
// A frame's commands gathered in managed memory and handed to the core in one
// call: no transition per draw, and no allocation once it has grown to fit.
namespace Fluxion.Rhi;

public sealed unsafe class CommandList(int capacity = 256)
{
    private Command[] commands = new Command[Math.Max(capacity, 16)];
    private int count;
    // A begin_pass points at its pass, and an upscale at its description, only while recorded: the arrays move.
    private PassDesc[] passes = new PassDesc[4];
    private int[] passAt = new int[4];
    private int passCount;
    private UpscaleDesc[] upscales = new UpscaleDesc[1];
    private int[] upscaleAt = new int[1];
    private int upscaleCount;

    public int Count => count;

    /// <summary>Empties the list, keeping its room.</summary>
    public void Clear() => count = passCount = upscaleCount = 0;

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

    /// <summary>offset = size = 0: the whole buffer. Bound in every pass, or for every submit's dispatches, whose
    /// shaders read it: a uniform slot nothing was bound to is not empty but undefined, and a card may stop at it.</summary>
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

    /// <summary>What the commands after it are for, up to the next name or the end of the list, in or outside a pass.
    /// Should the card stop or not answer, <see cref="Device.Diagnostics"/> and what the device tells say by these names
    /// what it was at, on Direct3D 12. Cut to <see cref="Rhi.MaxName"/> bytes of UTF-8; nothing is allocated.</summary>
    public void Name(ReadOnlySpan<char> name) => Push(CommandKind.Name) = Command.Named(name);

    /// <summary>offset = size = 0: the whole buffer. Outside a pass a dispatch's, inside a draw's. From a storage slot
    /// nothing was bound to a shader reads zeros, and it writes there to nowhere.</summary>
    public void SetStorageBuffer(uint slot, GpuBuffer buffer, uint offset = 0, uint size = 0)
    {
        ref Command c = ref Push(CommandKind.SetStorageBuffer, slot);
        c.Handle = buffer.Bits;
        c.Offset = offset;
        c.Size = size;
    }

    public void SetStorageTexture(uint slot, Texture texture, uint mip = 0)
    {
        ref Command c = ref Push(CommandKind.SetStorageTexture, slot);
        c.Handle = texture.Bits;
        c.Mip = mip;
    }

    public void SetBindless(Bindless table) => Push(CommandKind.SetBindless).Handle = table.Bits;

    private void Groups(CommandKind kind, uint x, uint y, uint z)
    {
        ref Command c = ref Push(kind);
        c.X = x;
        c.Y = y;
        c.Z = z;
    }

    /// <summary>Outside a pass.</summary>
    public void Dispatch(uint x, uint y = 1, uint z = 1) => Groups(CommandKind.Dispatch, x, y, z);
    public void DrawMesh(uint x, uint y = 1, uint z = 1) => Groups(CommandKind.DrawMesh, x, y, z);

    private void Indirect(CommandKind kind, GpuBuffer buffer, uint offset, uint drawCount, uint stride, GpuBuffer countBuffer, uint countOffset)
    {
        ref Command c = ref Push(kind);
        c.Handle = buffer.Bits;
        c.Offset = offset;
        c.DrawCount = drawCount;
        c.Stride = stride;
        c.CountOffset = countOffset;
        c.CountBuffer = countBuffer.Bits;
    }

    /// <summary>The <see cref="DispatchArguments"/> at offset.</summary>
    public void DispatchIndirect(GpuBuffer buffer, uint offset = 0) => Indirect(CommandKind.DispatchIndirect, buffer, offset, 1, 0, default, 0);

    /// <summary>drawCount <see cref="DrawArguments"/> stride bytes apart (zero: packed); with a count buffer, as many as its uint at countOffset says, up to drawCount.</summary>
    public void DrawIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Indirect(CommandKind.DrawIndirect, buffer, offset, drawCount, stride, countBuffer, countOffset);

    public void DrawIndexedIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Indirect(CommandKind.DrawIndexedIndirect, buffer, offset, drawCount, stride, countBuffer, countOffset);

    /// <summary>drawCount <see cref="DispatchArguments"/>, each a mesh draw's workgroups.</summary>
    public void DrawMeshIndirect(GpuBuffer buffer, uint offset = 0, uint drawCount = 1, uint stride = 0, GpuBuffer countBuffer = default, uint countOffset = 0) =>
        Indirect(CommandKind.DrawMeshIndirect, buffer, offset, drawCount, stride, countBuffer, countOffset);

    private void Barrier(BarrierOf what, ulong handle, Access after)
    {
        ref Command c = ref Push(CommandKind.Barrier, (uint)what);
        c.Handle = handle;
        c.After = after;
        c.Before = after;
    }

    /// <summary>Outside a pass: what wrote the buffer is seen by what reads (Read) or writes (Storage) it after.</summary>
    public void Barrier(GpuBuffer buffer, Access after) => Barrier(BarrierOf.Buffer, buffer.Bits, after);
    public void Barrier(Texture texture, Access after) => Barrier(BarrierOf.Texture, texture.Bits, after);
    /// <summary>Every storage write so far, before every read and write after.</summary>
    public void BarrierAll() => Barrier(BarrierOf.All, 0, Access.Storage);

    /// <summary>Outside a pass, on the graphics queue, where the caps have <see cref="Features.RayStructures"/>: from
    /// buffers made with <see cref="BufferUsage.Rays"/>, in Read.</summary>
    public void BuildRayMesh(RayMesh mesh, GpuBuffer vertices, GpuBuffer indices, RayBuild how = RayBuild.Build, uint vertexOffset = 0, uint indexOffset = 0)
    {
        ref Command c = ref Push(CommandKind.BuildRayMesh, (uint)how);
        c.Handle = mesh.Bits;
        c.Sampler = vertices.Bits;
        c.Offset = vertexOffset;
        c.IndexOffset = indexOffset;
        c.IndexBuffer = indices.Bits;
    }

    /// <summary>Into the memory it needs, once its <see cref="RayInfo"/> has CompactedBytes: its address is then another.</summary>
    public void CompactRayMesh(RayMesh mesh) => Push(CommandKind.CompactRayMesh).Handle = mesh.Bits;

    /// <summary>count <see cref="RayInstance"/> from offset, a multiple of 16; built again after any mesh in it is.</summary>
    public void BuildRayScene(RayScene scene, GpuBuffer instances, uint count, uint offset = 0)
    {
        ref Command c = ref Push(CommandKind.BuildRayScene);
        c.Handle = scene.Bits;
        c.Sampler = instances.Bits;
        c.Offset = offset;
        c.InstanceCount = count;
    }

    /// <summary>The scene shaders trace, a draw's inside a pass and a dispatch's outside, where the caps have
    /// <see cref="Features.RayQueries"/>. A shader that traces has to have one: a card may stop at none.</summary>
    public void SetRayScene(RayScene scene) => Push(CommandKind.SetRayScene).Handle = scene.Bits;

    /// <summary>Outside a pass, on the graphics queue, where the caps have <see cref="Features.Upscale"/>. The
    /// upscaler binds its own pipelines and tables: what a later draw or dispatch uses is bound again.</summary>
    public void Upscale(in UpscaleDesc upscale)
    {
        if (upscaleCount == upscales.Length)
        {
            Array.Resize(ref upscales, upscaleCount * 2);
            Array.Resize(ref upscaleAt, upscaleCount * 2);
        }
        upscales[upscaleCount] = upscale;
        upscaleAt[upscaleCount++] = count;
        Push(CommandKind.Upscale);
    }

    internal void RecordInto(void* device)
    {
        fixed (Command* c = commands)
        fixed (PassDesc* p = passes)
        fixed (UpscaleDesc* u = upscales)
        {
            for (int i = 0; i < passCount; i++) c[passAt[i]].Pass = p + i;
            for (int i = 0; i < upscaleCount; i++) c[upscaleAt[i]].Upscale = u + i;
            Native.fx_rhi_record(device, c, (nuint)count);
        }
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// The C# layer's ray meshes and scenes, on Direct3D 12's software device, which
// traces whatever the card can: built, compacted, refitted and traced.
using System.Numerics;
using Fluxion.Rhi;

static unsafe partial class Program
{
    // As ray-query.hlsl reads and writes them.
    record struct Ray(Vector3 Origin, float Nearest, Vector3 Direction, float Farthest);
    record struct Hit(float Distance, float Second, float Third, uint Number, uint Triangle, uint Range, uint Front, uint Instance);

    /// <summary>A triangle moved nearer by a refit and put in a scene twice: a ray ahead meets the first, one two to
    /// the right the second.</summary>
    static void RaysMeetATriangle()
    {
        const int Rays = 2, Patience = 1000;
        const float Farthest = 100;
        Device device;
        try { device = Device.Open(new DeviceDesc { Backend = Backend.D3D12, Software = true, Debug = true }); }
        catch (RhiException) { return; }
        using Device opened = device;
        if (!Has(device, Features.RayQueries)) return;

        Vector3[] positions = [new(0, 0, 2), new(0, 1, 2), new(1, 0, 2)];
        GpuBuffer vertices = device.CreateBuffer<Vector3>(BufferKind.Vertex, positions, usage: BufferUsage.Rays);
        GpuBuffer indices = device.CreateBuffer<ushort>(BufferKind.Index, [0, 1, 2, 0], usage: BufferUsage.Rays);
        RayMesh mesh = device.CreateRayMesh([new RayRange(0, 3)], 3, flags: RayFlags.Refittable | RayFlags.Compactable, label: "triangle");
        var list = new CommandList();
        list.BuildRayMesh(mesh, vertices, indices);
        device.Submit(list);
        for (int i = 0; i < Patience && device.InfoOf(mesh).CompactedBytes == 0; i++)
        {
            device.Flush();
            Thread.Sleep(1);
        }
        for (int i = 0; i < positions.Length; i++) positions[i].Z = 1;
        device.UpdateBuffer<Vector3>(vertices, 0, positions);
        list.Clear();
        list.CompactRayMesh(mesh);
        list.BuildRayMesh(mesh, vertices, indices, RayBuild.Refit);
        device.Submit(list);
        RayInfo info = device.InfoOf(mesh);
        Check(info.Address != 0 && info.Bytes == info.CompactedBytes, "a compacted ray mesh");

        var instances = new RayInstance[Rays];
        for (int i = 0; i < Rays; i++)
            instances[i] = new RayInstance { X = new(1, 0, 0, i * 2), Y = Vector4.UnitY, Z = Vector4.UnitZ, Number = (uint)i * 5, Mask = 0xFF, Mesh = info.Address };
        instances[1].Flags = RayInstanceFlags.FrontCcw;
        Check(instances[1].Number == 5 && instances[1].Mask == 0xFF && instances[1].Flags == RayInstanceFlags.FrontCcw, "an instance's packed fields");
        RayScene scene = device.CreateRayScene(Rays);
        Check(device.InfoOf(scene).Bytes > 0, "a ray scene's bytes");
        Shader shader = device.CreateShader(new ShaderSources { DxilCompute = Dxil("ray-query"), Label = "ray-query" });
        Pipeline tracer = device.CreateComputePipeline(shader, "ray-query");
        Ray[] rays = [new(new(0.25f, 0.5f, 0), 0, Vector3.UnitZ, Farthest), new(new(2.25f, 0.5f, 0), 0, Vector3.UnitZ, Farthest)];
        GpuBuffer records = Storage<RayInstance>(device, instances, BufferUsage.Rays), from = Storage<Ray>(device, rays);
        GpuBuffer into = Storage(device, (uint)(Rays * sizeof(Hit))), look = device.CreateBuffer<uint>(BufferKind.Uniform, [0xFF, Rays, 0, 0]);
        list.Clear();
        list.BuildRayScene(scene, records, Rays);
        list.Barrier(from, Access.Storage);
        list.Barrier(into, Access.Storage);
        list.SetPipeline(tracer);
        list.SetRayScene(scene);
        list.SetUniformBuffer(0, look);
        list.SetStorageBuffer(0, from);
        list.SetStorageBuffer(1, into);
        list.Dispatch(1);
        list.Barrier(into, Access.Read);
        device.Submit(list);
        var hits = new Hit[Rays];
        device.ReadBuffer<Hit>(into, 0, hits);
        for (uint i = 0; i < Rays; i++)
            Check(hits[i] is { Distance: 1 } hit && hit.Number == i * 5 && hit.Instance == i && hit.Front == 1 - i, $"ray {i} meets its instance");
        device.Destroy(scene);
        device.Destroy(mesh);
    }
}

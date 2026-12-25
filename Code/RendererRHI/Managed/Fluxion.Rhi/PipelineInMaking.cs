// SPDX-License-Identifier: MIT OR Apache-2.0
using Interop = Fluxion.Rhi.Native;

namespace Fluxion.Rhi;

/// <summary>Something of a device's being made on another thread. Each is finished once, on the device's thread, before the
/// device is disposed.</summary>
public abstract class InMaking<T>
{
    private readonly Task _making;
    private bool _finished;

    private protected InMaking(Action make, TaskScheduler scheduler) =>
        _making = Task.Factory.StartNew(make, CancellationToken.None, TaskCreationOptions.DenyChildAttach, scheduler);

    /// <summary>Whether <see cref="Finish"/> would not wait.</summary>
    public bool IsReady => _making.IsCompleted;

    /// <summary>What was made, waited for where it is not made yet; throws where the driver made none, as making it at once
    /// does.</summary>
    public T Finish()
    {
        if (_finished) throw new InvalidOperationException("what is in making is finished once");
        _finished = true;
        _making.Wait();
        return Take();
    }

    private protected abstract T Take();
}

/// <summary>A pipeline being made on another thread (<see cref="Device.BeginPipeline"/>), finished before its shader is
/// destroyed.</summary>
public sealed unsafe class PipelineInMaking : InMaking<Pipeline>
{
    private readonly Device _device;
    private readonly nint _work;

    internal PipelineInMaking(Device device, nint work, TaskScheduler scheduler) : base(() => Interop.fx_rhi_make_pipeline((void*)work), scheduler) =>
        (_device, _work) = (device, work);

    private protected override Pipeline Take() => _device.Finish(_work);
}

/// <summary>A buffer being made on another thread (<see cref="Device.BeginBuffer"/>).</summary>
public sealed unsafe class BufferInMaking : InMaking<GpuBuffer>
{
    private readonly Device _device;
    private readonly nint _work;
    private readonly nuint _size;
    private readonly string? _label;

    internal BufferInMaking(Device device, nint work, nuint size, string? label, TaskScheduler scheduler) : base(() => Interop.fx_rhi_make_store((void*)work), scheduler) =>
        (_device, _work, _size, _label) = (device, work, size, label);

    private protected override GpuBuffer Take() => _device.FinishBuffer(_work, _size, _label);
}

/// <summary>A texture being made on another thread (<see cref="Device.BeginTexture"/>).</summary>
public sealed unsafe class TextureInMaking : InMaking<Texture>
{
    private readonly Device _device;
    private readonly nint _work;
    private readonly TextureDesc _desc;
    private readonly string? _label;

    internal TextureInMaking(Device device, nint work, in TextureDesc desc, string? label, TaskScheduler scheduler) : base(() => Interop.fx_rhi_make_store((void*)work), scheduler) =>
        (_device, _work, _desc, _label) = (device, work, desc, label);

    private protected override Texture Take() => _device.FinishTexture(_work, _desc, _label);
}

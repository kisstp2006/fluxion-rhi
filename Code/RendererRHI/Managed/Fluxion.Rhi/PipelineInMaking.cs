// SPDX-License-Identifier: MIT OR Apache-2.0
using Interop = Fluxion.Rhi.Native;

namespace Fluxion.Rhi;

/// <summary>A pipeline being made on another thread (<see cref="Device.BeginPipeline"/>). Each is finished once, on the
/// device's thread, before its shader is destroyed or the device disposed.</summary>
public sealed unsafe class PipelineInMaking
{
    private readonly Device _device;
    private readonly nint _work;
    private readonly Task _making;
    private bool _finished;

    internal PipelineInMaking(Device device, nint work, TaskScheduler scheduler)
    {
        (_device, _work) = (device, work);
        _making = Task.Factory.StartNew(() => Interop.fx_rhi_make_pipeline((void*)work), CancellationToken.None, TaskCreationOptions.DenyChildAttach, scheduler);
    }

    /// <summary>Whether <see cref="Finish"/> would return at once.</summary>
    public bool IsReady => _making.IsCompleted;

    /// <summary>The pipeline, waited for where it is not made yet; throws where the driver made none, as
    /// <see cref="Device.CreatePipeline"/> does.</summary>
    public Pipeline Finish()
    {
        if (_finished) throw new InvalidOperationException("a pipeline in making is finished once");
        _finished = true;
        _making.Wait();
        return _device.Finish(_work);
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0

const std = @import("std");

const c_flags: []const []const u8 = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" };
const core_dir = "Code/RendererRHI/";
const impl_dir = core_dir ++ "Implementation/";
const test_dir = "UnitTests/RendererTest/RHI/";

/// The device, its checks and the backend that draws nothing: built for
/// every target.
const core_sources: []const []const u8 = &.{
    "fluxion_rhi_format.c",
    "fluxion_rhi_pool.c",
    "fluxion_rhi_device.c",
    "fluxion_rhi_resources.c",
    "fluxion_rhi_record.c",
    "fluxion_rhi_validate.c",
    "fluxion_rhi_timing.c",
    "fluxion_rhi_patience.c",
    "fluxion_rhi_readback.c",
    "Null/fluxion_rhi_none.c",
};

/// What the OpenGL backend and the WebGL one share.
const glcommon_source = "GLCommon/fluxion_rhi_glcommon.c";

/// The GL rules of both APIs, built once for the two.
const gl_rules_source = "GL/fluxion_rhi_gl_rules.c";

/// The OpenGL backend: built once for each API it talks to.
const gl_sources: []const []const u8 = &.{
    "GL/fluxion_rhi_gl_device.c",
    "GL/fluxion_rhi_gl_caps.c",
    "GL/fluxion_rhi_gl_resources.c",
    "GL/fluxion_rhi_gl_shaders.c",
    "GL/fluxion_rhi_gl_submit.c",
};

/// The WebGL 2 backend: in a browser, and off one against Fluxion WebGL's stub for its tests.
const webgl_sources: []const []const u8 = &.{
    "WebGL/fluxion_rhi_webgl_device.c",
    "WebGL/fluxion_rhi_webgl_resources.c",
    "WebGL/fluxion_rhi_webgl_shaders.c",
    "WebGL/fluxion_rhi_webgl_submit.c",
};

/// What Direct3D 11 and 12 share.
const d3dcommon_source = "D3DCommon/fluxion_rhi_d3d.c";

/// AMD's upscaler, for the Direct3D 12 and Vulkan backends on Windows.
const upscale_source = "Upscale/fluxion_rhi_ffx.c";

/// The Direct3D 11 backend, on Windows.
const d3d11_sources: []const []const u8 = &.{
    "D3D11/fluxion_rhi_d3d11_device.c",
    "D3D11/fluxion_rhi_d3d11_resources.c",
    "D3D11/fluxion_rhi_d3d11_shaders.c",
    "D3D11/fluxion_rhi_d3d11_shared.c",
    "D3D11/fluxion_rhi_d3d11_surface.c",
    "D3D11/fluxion_rhi_d3d11_submit.c",
};

/// The Direct3D 12 backend, on Windows.
const d3d12_sources: []const []const u8 = &.{
    "D3D12/fluxion_rhi_d3d12_device.c",
    "D3D12/fluxion_rhi_d3d12_fault.c",
    "D3D12/fluxion_rhi_d3d12_marks.c",
    "D3D12/fluxion_rhi_d3d12_queue.c",
    "D3D12/fluxion_rhi_d3d12_rays.c",
    "D3D12/fluxion_rhi_d3d12_resources.c",
    "D3D12/fluxion_rhi_d3d12_shaders.c",
    "D3D12/fluxion_rhi_d3d12_shared.c",
    "D3D12/fluxion_rhi_d3d12_surface.c",
    "D3D12/fluxion_rhi_d3d12_submit.c",
};

/// The Vulkan backend, wherever a loader can be opened.
const vulkan_sources: []const []const u8 = &.{
    "Vulkan/fluxion_rhi_vulkan_device.c",
    "Vulkan/fluxion_rhi_vulkan_queue.c",
    "Vulkan/fluxion_rhi_vulkan_rays.c",
    "Vulkan/fluxion_rhi_vulkan_resources.c",
    "Vulkan/fluxion_rhi_vulkan_shaders.c",
    "Vulkan/fluxion_rhi_vulkan_shared.c",
    "Vulkan/fluxion_rhi_vulkan_surface.c",
    "Vulkan/fluxion_rhi_vulkan_submit.c",
};

/// Which backends beyond the null one a library is built with.
const Backends = struct { gl: bool, webgl: bool, d3d: bool = false, vulkan: bool = false };

/// A target's own: OpenGL and Vulkan where a native context can be, WebGL in
/// a browser, Direct3D on Windows.
fn backendsOf(target: std.Build.ResolvedTarget) Backends {
    const wasm = target.result.cpu.arch.isWasm();
    return .{ .gl = !wasm, .webgl = wasm, .d3d = target.result.os.tag == .windows, .vulkan = !wasm };
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{ .default_target = oldestProcessor(b) });
    const optimize = b.standardOptimizeOption(.{});
    // The core is always optimised: a Debug build of it says nothing.
    const core_optimize: std.lang.Optimize = if (optimize == .debug) .fast else optimize;
    const wasm = target.result.cpu.arch.isWasm();

    const own = backendsOf(target);
    const static = coreLibrary(b, target, core_optimize, "fluxion_rhi_static", .static, own);
    const shared = coreLibrary(b, target, core_optimize, "fluxion_rhi", .dynamic, own);
    const native = b.step("native", "Build the C core as a static and a shared library, with its headers");
    native.dependOn(&b.addInstallArtifact(static, .{}).step);
    if (!wasm) native.dependOn(&b.addInstallArtifact(shared, .{}).step);
    // AMD's upscaler, as AMD builds and signs it, beside the shared library where a folder of it is given.
    if (b.option([]const u8, "ffx", "A folder with AMD's amd_fidelityfx_dx12.dll and amd_fidelityfx_vk.dll, installed beside the library")) |ffx| {
        for ([_][]const u8{ "amd_fidelityfx_dx12.dll", "amd_fidelityfx_vk.dll" }) |name|
            native.dependOn(&b.addInstallBinFile(.{ .cwd_relative = b.pathJoin(&.{ ffx, name }) }, name).step);
    }
    b.getInstallStep().dependOn(native);

    // zig build test: the C API from C, on the backend that needs no GPU.
    const c_test_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    includes(b, c_test_mod, own);
    c_test_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "native_c.c"), .flags = c_flags });
    c_test_mod.linkLibrary(static);
    const c_test = b.addExecutable(.{ .name = "fluxion-rhi-c-tests", .root_module = c_test_mod });
    const run_c_test = b.addRunArtifact(c_test);
    run_c_test.expectExitCode(0);
    const test_step = b.step("test", "Run the C API tests, and build the core for a browser");
    test_step.dependOn(&run_c_test.step);

    // The OpenGL backend's rules and books, and caps from a scripted driver.
    if (own.gl) {
        const gl_test_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        includes(b, gl_test_mod, own);
        gl_test_mod.addIncludePath(b.path(impl_dir));
        gl_test_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "gl_c.c"), .flags = c_flags });
        gl_test_mod.linkLibrary(static);
        const gl_test = b.addExecutable(.{ .name = "fluxion-rhi-gl-tests", .root_module = gl_test_mod });
        const run_gl_test = b.addRunArtifact(gl_test);
        run_gl_test.expectExitCode(0);
        test_step.dependOn(&run_gl_test.step);
    }

    // The WebGL backend against Fluxion WebGL's recording stub: what it said
    // to the page, and what it worked out before it did.
    if (!target.result.cpu.arch.isWasm()) {
        const stubbed: Backends = .{ .gl = false, .webgl = true };
        const webgl_test_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        includes(b, webgl_test_mod, stubbed);
        webgl_test_mod.addIncludePath(b.path(impl_dir));
        webgl_test_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "webgl_c.c"), .flags = c_flags });
        webgl_test_mod.linkLibrary(coreLibrary(b, target, optimize, "fluxion_rhi_webgl_stub", .static, stubbed));
        const webgl_test = b.addExecutable(.{ .name = "fluxion-rhi-webgl-tests", .root_module = webgl_test_mod });
        const run_webgl_test = b.addRunArtifact(webgl_test);
        run_webgl_test.expectExitCode(0);
        test_step.dependOn(&run_webgl_test.step);
    }

    // The Direct3D backends' rules: readback, formats, state, the HLSL key, caps.
    if (own.d3d) {
        const d3d_test_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        includes(b, d3d_test_mod, own);
        d3d_test_mod.addIncludePath(b.path(impl_dir));
        d3d_test_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "d3d_c.c"), .flags = c_flags });
        d3d_test_mod.linkLibrary(static);
        const d3d_test = b.addExecutable(.{ .name = "fluxion-rhi-d3d-tests", .root_module = d3d_test_mod });
        const run_d3d_test = b.addRunArtifact(d3d_test);
        run_d3d_test.expectExitCode(0);
        test_step.dependOn(&run_d3d_test.step);
    }

    // zig build test-gpu: every backend this machine has, drawing for real.
    // C11 still, with C23's #embed for the shaders it shares with the tests
    // beyond drawing, in Data/Base/Shaders/Tests/.
    const embed_flags = std.mem.concat(b.allocator, []const u8, &.{ c_flags, &.{"-Wno-c23-extensions"} }) catch @panic("OOM");
    const gpu_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    includes(b, gpu_mod, own);
    gpu_mod.addIncludePath(b.path("Tools/Common"));
    gpu_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "gpu_c.c"), .flags = embed_flags });
    gpu_mod.linkLibrary(static);
    if (target.result.os.tag == .windows) for ([_][]const u8{ "user32", "gdi32", "opengl32" }) |lib| gpu_mod.linkSystemLibrary(lib, .{});
    const gpu_test = b.addExecutable(.{ .name = "fluxion-rhi-gpu-tests", .root_module = gpu_mod });
    const run_gpu_test = b.addRunArtifact(gpu_test);
    run_gpu_test.expectExitCode(0);
    const gpu_step = b.step("test-gpu", "Run each backend this machine has on its GPU");
    gpu_step.dependOn(&run_gpu_test.step);

    // And beyond drawing, on each card, with its shaders embedded the same way.
    const compute_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    includes(b, compute_mod, own);
    compute_mod.addIncludePath(b.path("Tools/Common"));
    compute_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "compute_c.c"), .flags = embed_flags });
    compute_mod.linkLibrary(static);
    if (target.result.os.tag == .windows) for ([_][]const u8{ "user32", "gdi32", "opengl32" }) |lib| compute_mod.linkSystemLibrary(lib, .{});
    const compute_test = b.addExecutable(.{ .name = "fluxion-rhi-compute-tests", .root_module = compute_mod });
    const run_compute_test = b.addRunArtifact(compute_test);
    run_compute_test.expectExitCode(0);
    gpu_step.dependOn(&run_compute_test.step);

    // zig build test-inside: the Direct3D and Vulkan backends from the
    // inside, where what is drawn does not tell.
    const inside_step = b.step("test-inside", "Look at the Direct3D and Vulkan backends from the inside");
    for ([_][]const u8{ "d3d11", "d3d12", "vulkan" }, [_]bool{ own.d3d, own.d3d, own.vulkan }) |name, has| {
        if (!has) continue;
        const inside_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        includes(b, inside_mod, own);
        inside_mod.addIncludePath(b.path(impl_dir));
        inside_mod.addCSourceFile(.{ .file = b.path(b.fmt(test_dir ++ "{s}_c.c", .{name})), .flags = embed_flags });
        inside_mod.linkLibrary(static);
        if (own.d3d) inside_mod.linkSystemLibrary("user32", .{});
        const inside_test = b.addExecutable(.{ .name = b.fmt("fluxion-rhi-{s}-tests", .{name}), .root_module = inside_mod });
        const run_inside_test = b.addRunArtifact(inside_test);
        run_inside_test.expectExitCode(0);
        inside_step.dependOn(&run_inside_test.step);
    }
    gpu_step.dependOn(inside_step);

    // zig build test-rays: ray meshes and scenes, on the software device
    // alone; test-gpu runs them on each card too.
    const rays_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    includes(b, rays_mod, own);
    rays_mod.addIncludePath(b.path("Tools/Common"));
    rays_mod.addCSourceFile(.{ .file = b.path(test_dir ++ "rays_c.c"), .flags = embed_flags });
    rays_mod.linkLibrary(static);
    const rays_test = b.addExecutable(.{ .name = "fluxion-rhi-rays-tests", .root_module = rays_mod });
    const run_rays_software = b.addRunArtifact(rays_test);
    run_rays_software.addArg("software");
    run_rays_software.expectExitCode(0);
    b.step("test-rays", "Trace rays on Direct3D 12's software device").dependOn(&run_rays_software.step);
    const run_rays_test = b.addRunArtifact(rays_test);
    run_rays_test.expectExitCode(0);
    gpu_step.dependOn(&run_rays_test.step);

    // zig build bench [-- --out rhi.json]: draws, state changes, recording
    // and uploads on every backend this machine opens.
    const bench_mod = b.createModule(.{ .target = target, .optimize = core_optimize, .link_libc = true });
    includes(b, bench_mod, own);
    bench_mod.addIncludePath(b.path("Tools/Common"));
    // C11 still, with C23's #embed for its shaders in Data/Base/Shaders/Bench/.
    bench_mod.addCSourceFile(.{ .file = b.path("Tools/Bench/bench.c"), .flags = embed_flags });
    bench_mod.linkLibrary(static);
    if (target.result.os.tag == .windows) for ([_][]const u8{ "user32", "gdi32", "opengl32" }) |lib| bench_mod.linkSystemLibrary(lib, .{});
    const bench = b.addExecutable(.{ .name = "fluxion-rhi-bench", .root_module = bench_mod });
    const run_bench = b.addRunArtifact(bench);
    run_bench.addPassthruArgs();
    b.step("bench", "Time draws, state changes, recording and uploads on each backend").dependOn(&run_bench.step);

    // zig build test-c3: the C3 module's tests, against the static library.
    const c3c = b.option([]const u8, "c3c", "Path to the C3 compiler (c3c)") orelse "c3c";
    const c3 = b.addSystemCommand(&.{ c3c, "compile-test", "--test-quiet" });
    c3.addFileArg2(b.path(core_dir ++ "C3/fluxion_rhi.c3"), .{ .make_absolute = true });
    c3.addFileArg2(b.path(test_dir ++ "fluxion_rhi_test.c3"), .{ .make_absolute = true });
    c3.addFileArg2(b.path(test_dir ++ "fluxion_rhi_compute_test.c3"), .{ .make_absolute = true });
    c3.addArg("-l");
    c3.addFileArg2(static.getEmittedBin(), .{ .make_absolute = true });
    // user32 for the window an HDR surface is made on.
    if (target.result.os.tag == .windows) c3.addArgs(&.{ "-l", "kernel32", "-l", "user32" });
    c3.addArg("--obj-out");
    _ = c3.addOutputDirectoryArg2("c3-obj", .{ .make_absolute = true });
    c3.addArg("-o");
    _ = c3.addOutputFileArg2("fluxion-rhi-c3-tests", .{ .make_absolute = true });
    const c3_scratch = b.addWriteFiles();
    _ = c3_scratch.add("README", "c3c working directory");
    c3.setCwd(c3_scratch.getDirectory());
    b.step("test-c3", "Run the C3 module's tests").dependOn(&c3.step);

    // zig build test-managed: the C# layer against the shared library, with
    // the tests' .fxs shaders compiled by Fluxion Shader. Only this package's
    // own build asks for that one, so a program using the library never
    // fetches it.
    const dotnet = b.option([]const u8, "dotnet", "Path to the .NET SDK's dotnet") orelse "dotnet";
    const managed = b.addSystemCommand(&.{ dotnet, "run", "--project" });
    managed.addFileArg(b.path(test_dir ++ "Fluxion.Rhi.Tests/Fluxion.Rhi.Tests.csproj"));
    managed.addArgs(&.{ "--configuration", "Release" });
    managed.addDirectoryArg2(shared.getEmittedBin().dirname(), .{ .prefix = "--property:FluxionRhiNativeDir=", .make_absolute = true });
    if (b.isRoot()) if (b.lazyDependency("fluxion_shader", .{ .target = target })) |shader| {
        managed.addDirectoryArg2(shader.path(""), .{ .prefix = "--property:FluxionShaderRoot=", .make_absolute = true });
        managed.addDirectoryArg2(nativeOf(shader, "fluxion_shader").getEmittedBin().dirname(), .{ .prefix = "--property:FluxionShaderNativeDir=", .make_absolute = true });
        // Direct3D 12's DXIL through the DXC it fetches.
        if (dxcFolder(target)) |folder| if (shader.builder.lazyDependency("dxc", .{})) |dxc|
            managed.addDirectoryArg2(dxc.path(folder), .{ .prefix = "--property:FluxionDxcDir=", .make_absolute = true });
    };
    b.step("test-managed", "Run the C# layer's tests (.NET 10)").dependOn(&managed.step);
    for ([_]std.Target.Os.Tag{ .freestanding, .wasi }) |os| {
        const page = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = os });
        test_step.dependOn(&coreLibrary(b, page, .small, "fluxion_rhi_page", .static, backendsOf(page)).step);
    }
}

/// The headers the core and everything over it include: its own and the
/// Fluxion Foundation's, with its stand-ins for a C library where a browser
/// build has none; Fluxion GL's and Fluxion Dyn's for OpenGL; Fluxion WebGL's
/// for WebGL.
fn includes(b: *std.Build, m: *std.Build.Module, backends: Backends) void {
    m.addIncludePath(b.path(core_dir));
    if (backends.gl) {
        const gl = b.dependency("fluxion_gl", .{});
        m.addIncludePath(gl.path("Code/RendererGL"));
        m.addIncludePath(gl.path("Code/RendererGL/Implementation"));
    }
    if (backends.gl or backends.d3d or backends.vulkan) m.addIncludePath(b.dependency("fluxion_dyn", .{}).path("Code/Foundation/System"));
    if (backends.d3d) m.addIncludePath(b.dependency("fluxion_d3d", .{}).path("Code/RendererD3D"));
    if (backends.vulkan) {
        const vulkan = b.dependency("fluxion_vulkan", .{});
        m.addIncludePath(vulkan.path("Code/RendererVulkan"));
        m.addIncludePath(vulkan.path("Code/RendererVulkan/Implementation"));
        m.addIncludePath(vulkan.builder.dependency("vulkan_headers", .{}).path("include"));
    }
    if (backends.webgl) m.addIncludePath(b.dependency("fluxion_webgl", .{}).path("Code/RendererWebGL"));
    const foundation = b.dependency("fluxion_foundation", .{});
    m.addIncludePath(foundation.path("Code/Foundation/Basics"));
    m.addIncludePath(foundation.path("Code/Foundation/Testing"));
    const target = m.resolved_target.?;
    if (target.result.os.tag == .freestanding) m.addIncludePath(foundation.path("Code/Foundation/Basics/freestanding"));
}

fn coreLibrary(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    name: []const u8,
    linkage: std.builtin.LinkMode,
    backends: Backends,
) *std.Build.Step.Compile {
    const shared = linkage == .dynamic;
    const m = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = target.result.os.tag != .freestanding, .pic = true });
    includes(b, m, backends);
    var flags: std.ArrayList([]const u8) = .empty;
    flags.appendSlice(b.allocator, c_flags) catch @panic("OOM");
    if (shared) flags.appendSlice(b.allocator, &.{ "-DFX_RHI_SHARED", "-DFX_RHI_BUILD" }) catch @panic("OOM");
    if (backends.gl or backends.webgl) m.addCSourceFile(.{ .file = b.path(impl_dir ++ glcommon_source), .flags = flags.items });
    if (backends.gl) {
        flags.append(b.allocator, "-DFX_RHI_WITH_GL") catch @panic("OOM");
        m.addCSourceFile(.{ .file = b.path(impl_dir ++ gl_rules_source), .flags = flags.items });
        // Android has ES alone, under the GL backend's name.
        const apis: []const [2][]const u8 = if (target.result.abi.isAndroid())
            &.{.{ "-DFX_RHI_GL_ES=1", "-DFX_RHI_GL_PREFIX=fx_rhi__gl_" }}
        else
            &.{ .{ "-DFX_RHI_GL_ES=0", "-DFX_RHI_GL_PREFIX=fx_rhi__gl_" }, .{ "-DFX_RHI_GL_ES=1", "-DFX_RHI_GL_PREFIX=fx_rhi__gles_" } };
        for (apis) |api| {
            const api_flags = std.mem.concat(b.allocator, []const u8, &.{ flags.items, &api }) catch @panic("OOM");
            m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = gl_sources, .flags = api_flags });
        }
        // The tables and their loader travel inside: one library to link.
        m.addCSourceFile(.{ .file = b.dependency("fluxion_gl", .{}).path("Code/RendererGL/Implementation/fluxion_gl.c"), .flags = c_flags });
    }
    if (backends.d3d) {
        flags.appendSlice(b.allocator, &.{ "-DFX_RHI_WITH_D3D11", "-DFX_RHI_WITH_D3D12" }) catch @panic("OOM");
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = &.{d3dcommon_source}, .flags = flags.items });
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = d3d11_sources, .flags = flags.items });
        // C11 still, with C23's #embed for the mip shaders in Data/Base/Shaders/D3D12/.
        const d3d12_flags = std.mem.concat(b.allocator, []const u8, &.{ flags.items, &.{"-Wno-c23-extensions"} }) catch @panic("OOM");
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = d3d12_sources, .flags = d3d12_flags });
        m.addCSourceFile(.{ .file = b.dependency("fluxion_d3d", .{}).path("Code/RendererD3D/Implementation/fluxion_d3d.c"), .flags = c_flags });
    }
    if (backends.vulkan) {
        flags.append(b.allocator, "-DFX_RHI_WITH_VULKAN") catch @panic("OOM");
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = vulkan_sources, .flags = flags.items });
        m.addCSourceFile(.{ .file = b.dependency("fluxion_vulkan", .{}).path("Code/RendererVulkan/Implementation/fluxion_vulkan.c"), .flags = c_flags });
    }
    // Off Windows it says that there is none.
    if (backends.d3d or backends.vulkan)
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = &.{upscale_source}, .flags = flags.items });
    // The loader the GL tables, the Direct3D DLLs and Vulkan are opened through, inside.
    if (backends.gl or backends.d3d or backends.vulkan) {
        m.addCSourceFile(.{ .file = b.dependency("fluxion_dyn", .{}).path("Code/Foundation/System/Implementation/fluxion_dyn.c"), .flags = c_flags });
        if (target.result.os.tag == .windows) m.linkSystemLibrary("kernel32", .{});
    }
    if (backends.webgl) {
        flags.append(b.allocator, "-DFX_RHI_WITH_WEBGL") catch @panic("OOM");
        m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = webgl_sources, .flags = flags.items });
        // Its helpers travel inside; its calls are the page's imports, or off a browser the stub.
        const webgl = b.dependency("fluxion_webgl", .{});
        m.addCSourceFile(.{ .file = webgl.path("Code/RendererWebGL/Implementation/fluxion_webgl.c"), .flags = c_flags });
        if (!target.result.cpu.arch.isWasm())
            m.addCSourceFile(.{ .file = webgl.path("Code/RendererWebGL/Implementation/NoImpl/fluxion_webgl_stub.c"), .flags = c_flags });
    }
    m.addCSourceFiles(.{ .root = b.path(impl_dir), .files = core_sources, .flags = flags.items });
    const lib = b.addLibrary(.{ .name = name, .linkage = linkage, .root_module = m });
    // Its stack probes (__chkstk_ms on Windows) come from compiler-rt, which a
    // C3 or C program linking the static library would not otherwise have.
    if (!shared) lib.bundle_compiler_rt = true;
    inline for (.{ "fluxion_rhi.h", "fluxion_rhi_backend.h" }) |header|
        lib.installHeader(b.path(core_dir ++ header), header);
    lib.installHeader(b.dependency("fluxion_foundation", .{}).path("Code/Foundation/Basics/fluxion_basics.h"), "fluxion_basics.h");
    return lib;
}

/// A library a dependency builds for its `native` step.
fn nativeOf(dep: *std.Build.Dependency, name: []const u8) *std.Build.Step.Compile {
    const native = dep.builder.top_level_steps.get("native") orelse @panic("no native step");
    for (native.step.dependencies.items) |step| {
        const install = step.cast(std.Build.Step.InstallArtifact) orelse continue;
        if (std.mem.eql(u8, install.artifact.name, name)) return install.artifact;
    }
    std.debug.panic("no {s} in the native step", .{name});
}

/// Where DXC's package keeps `dxcompiler.dll` and `dxil.dll` for `target`;
/// null off Windows.
fn dxcFolder(target: std.Build.ResolvedTarget) ?[]const u8 {
    if (target.result.os.tag != .windows) return null;
    return switch (target.result.cpu.arch) {
        .x86_64 => "bin/x64",
        .aarch64 => "bin/arm64",
        .x86 => "bin/x86",
        else => null,
    };
}

/// The oldest processor the library runs on, stated so that it does not depend
/// on the building computer's own: x86-64-v3 (AVX2 and FMA), as the games
/// compiled ahead of time are for. `-Dcpu` names another. A computer of another
/// kind builds for itself.
fn oldestProcessor(b: *std.Build) std.Target.Query {
    if (b.graph.host.result.cpu.arch != .x86_64) return .{};
    return .{ .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 } };
}

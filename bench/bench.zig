// SPDX-License-Identifier: CC0-1.0

//! Draw calls, state changes, recording and uploads, timed on every backend
//! this machine opens.
//!
//!   zig build bench                                  timings, printed
//!   zig build bench -- --out rhi.json                and written as fluxion-bench-v1
//!   zig build bench -- --backend d3d12,vulkan        some backends only
//!   zig build bench -- --only state --quick          some cases, five rounds
//!
//! Every device draws into a 64x64 texture and never presents, so no window
//! is shown and nothing waits for a display. OpenGL needs a context, which
//! this program makes on a hidden window of its own (Windows only).
//!
//! Two times are taken where they differ:
//!   `-submit`  the CPU's side: recording, validation and handing the list to
//!              the backend. A queue may still be working when it returns.
//!   `-finish`  the same, then the 64x64 target read back. The read is a copy
//!              the device must wait for, after everything before it in the
//!              queue, so this is the time until the GPU has done the work -
//!              plus a 16 KiB readback, which `readback-64x64` times alone.
//! Uploads are timed the CPU's side only, and once with that readback after
//! them (`-finish`), which on an in-order queue waits for the copy too.

const std = @import("std");
const builtin = @import("builtin");
const rhi = @import("fluxion_rhi");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const lib_name = "rhi";

const draw_count = 2000;
const target_size = 64;
const upload_bytes = 4 << 20;
const upload_texture_size = 1024;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);

    var options: Options = .{};
    var backend_list: []const u8 = "none,d3d11,d3d12,vulkan,gl";
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const value = if (i + 1 < args.len) args[i + 1] else "";
        if (std.mem.eql(u8, a, "--out")) {
            options.out_path = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--only")) {
            options.only = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--backend")) {
            backend_list = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--rounds")) {
            options.rounds = std.math.clamp(try std.fmt.parseInt(usize, value, 10), 1, max_rounds);
            i += 1;
        } else if (std.mem.eql(u8, a, "--quick")) {
            options.rounds = 5;
        } else {
            std.debug.print("unknown argument: {s}\n", .{a});
            return error.BadArgument;
        }
    }

    var stdout_buffer: [4096]u8 = undefined;
    var stdout: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const out = &stdout.interface;
    defer out.flush() catch {};

    var bench: Bench = .{ .io = io, .arena = arena, .out = out, .options = options };
    try bench.header();

    // What is uploaded: the same bytes every run.
    const upload_data = try arena.alloc(u8, upload_bytes);
    var prng = std.Random.DefaultPrng.init(0x0b1e_c7ed);
    prng.random().bytes(upload_data);

    // Recording alone: an array of commands, the same on every backend.
    {
        var device = try rhi.Device.init(gpa, .{ .backend = .none });
        defer device.deinit();
        var scene = try Scene.init(&device, gpa);
        var c: Recording = .{ .device = &device, .scene = &scene };
        try bench.run("cpu/record-2000-draws", &c, .{ .units = draw_count + 4, .unit_name = "commands_s" });
    }

    var names = std.mem.tokenizeScalar(u8, backend_list, ',');
    while (names.next()) |name| {
        const which = std.meta.stringToEnum(rhi.Select, name) orelse {
            std.debug.print("unknown backend: {s}\n", .{name});
            return error.BadArgument;
        };
        benchBackend(&bench, gpa, which, upload_data) catch |err| {
            try out.print("{s}: skipped, {t}\n", .{ name, err });
            try out.flush();
            try bench.skipped.append(arena, try std.fmt.allocPrint(arena, "{s}: {t}", .{ name, err }));
        };
    }

    try bench.finish(gpa);
}

fn benchBackend(bench: *Bench, gpa: Allocator, which: rhi.Select, upload_data: []const u8) !void {
    var gl_window: ?GlWindow = null;
    defer if (gl_window) |*w| w.deinit();
    var desc: rhi.DeviceDesc = .{ .backend = which };
    if (which == .gl) {
        if (builtin.os.tag != .windows) return error.Unsupported;
        gl_window = try GlWindow.init();
        desc.gl = gl_window.?.hooks();
    }

    var device = try rhi.Device.init(gpa, desc);
    defer device.deinit();
    const info = device.info();
    try bench.gpus.append(bench.arena, try std.fmt.allocPrint(bench.arena, "{s}: {s}", .{ @tagName(which), info.renderer }));
    try bench.out.print("-- {f}\n", .{info});

    var scene = Scene.init(&device, gpa) catch |err| {
        std.debug.print("{s}: {s}\n", .{ @tagName(which), device.diagnostics() });
        return err;
    };

    const b = @tagName(which);
    const a = bench.arena;
    {
        var c: Frame(.plain, .submit) = .{ .device = &device, .scene = &scene };
        try bench.run(try std.fmt.allocPrint(a, "{s}/draws-2000-submit", .{b}), &c, .{ .units = draw_count, .unit_name = "draws_s" });
    }
    {
        var c: Frame(.plain, .finish) = .{ .device = &device, .scene = &scene };
        try bench.run(try std.fmt.allocPrint(a, "{s}/draws-2000-finish", .{b}), &c, .{ .units = draw_count, .unit_name = "draws_s" });
    }
    {
        var c: Frame(.state_changes, .submit) = .{ .device = &device, .scene = &scene };
        try bench.run(try std.fmt.allocPrint(a, "{s}/state-changes-2000-submit", .{b}), &c, .{ .units = draw_count, .unit_name = "draws_s" });
        bench.addStateChangeCost(try std.fmt.allocPrint(a, "{s}/draws-2000-submit", .{b}));
    }
    {
        var c: Frame(.state_changes, .finish) = .{ .device = &device, .scene = &scene };
        try bench.run(try std.fmt.allocPrint(a, "{s}/state-changes-2000-finish", .{b}), &c, .{ .units = draw_count, .unit_name = "draws_s" });
        bench.addStateChangeCost(try std.fmt.allocPrint(a, "{s}/draws-2000-finish", .{b}));
    }
    // `none` keeps no bytes: an upload to it is a function call, not a copy.
    if (which == .none) return;
    {
        var c: Readback = .{ .device = &device, .scene = &scene };
        try bench.run(try std.fmt.allocPrint(a, "{s}/readback-64x64", .{b}), &c, .{});
    }
    {
        var c: Upload(.buffer_dynamic, .submit) = .{ .device = &device, .scene = &scene, .data = upload_data };
        try bench.run(try std.fmt.allocPrint(a, "{s}/upload-buffer-dynamic-4mib", .{b}), &c, .{});
    }
    {
        var c: Upload(.buffer_static, .submit) = .{ .device = &device, .scene = &scene, .data = upload_data };
        try bench.run(try std.fmt.allocPrint(a, "{s}/upload-buffer-static-4mib", .{b}), &c, .{});
    }
    {
        var c: Upload(.buffer_static, .finish) = .{ .device = &device, .scene = &scene, .data = upload_data };
        try bench.run(try std.fmt.allocPrint(a, "{s}/upload-buffer-static-4mib-finish", .{b}), &c, .{});
    }
    {
        var c: Upload(.texture, .submit) = .{ .device = &device, .scene = &scene, .data = upload_data };
        try bench.run(try std.fmt.allocPrint(a, "{s}/upload-texture-1024-rgba8", .{b}), &c, .{});
    }
    {
        var c: Upload(.texture, .finish) = .{ .device = &device, .scene = &scene, .data = upload_data };
        try bench.run(try std.fmt.allocPrint(a, "{s}/upload-texture-1024-rgba8-finish", .{b}), &c, .{});
    }
}

// -------------------------------------------------------------------------
// What is drawn
// -------------------------------------------------------------------------

const Vertex = extern struct { position: [3]f32, colour: [4]f32 };

/// Everything a case draws with, made once per device.
const Scene = struct {
    target: rhi.Texture,
    /// Colour per vertex.
    plain: rhi.Pipeline,
    /// Colour from a uniform block, blended: a different shader, blend state
    /// and binding from `plain`.
    look: rhi.Pipeline,
    triangles: rhi.Buffer,
    looks: [2]rhi.Buffer,
    dynamic_buffer: rhi.Buffer,
    static_buffer: rhi.Buffer,
    upload_texture: rhi.Texture,
    gpa: Allocator,

    fn init(device: *rhi.Device, gpa: Allocator) !Scene {
        const target = try device.createTexture(.{ .width = target_size, .height = target_size, .usage = .{ .render_target = true } });
        const attributes = [_]rhi.VertexAttribute{
            .{ .location = 0, .format = .float3, .offset = 0 },
            .{ .location = 1, .format = .float4, .offset = 12 },
        };
        const layouts = [_]rhi.VertexBufferLayout{.{ .stride = @sizeOf(Vertex) }};

        const plain_shader = try device.createShader(.{
            .glsl = .{ .vertex = glsl_vertex, .fragment = glsl_shaded },
            .hlsl = .{ .vertex = hlsl_vertex, .fragment = hlsl_shaded },
            .spirv = .{ .vertex = spirv_vertex, .fragment = spirv_shaded },
        });
        const look_shader = try device.createShader(.{
            .glsl = .{ .vertex = glsl_vertex, .fragment = glsl_look },
            .hlsl = .{ .vertex = hlsl_vertex, .fragment = hlsl_look },
            .spirv = .{ .vertex = spirv_vertex, .fragment = spirv_look },
        });
        const plain = try device.createPipeline(.{ .shader = plain_shader, .attributes = &attributes, .buffers = &layouts });
        const look = try device.createPipeline(.{
            .shader = look_shader,
            .attributes = &attributes,
            .buffers = &layouts,
            .blend = .alpha,
            .uniform_blocks = &.{"Look"},
        });

        // Small triangles in a grid across the target, each its own draw.
        var vertices: [draw_count * 3]Vertex = undefined;
        for (0..draw_count) |k| {
            const x = @as(f32, @floatFromInt(k % 50)) / 25 - 1;
            const y = @as(f32, @floatFromInt(k / 50)) / 20 - 1;
            const colour: [4]f32 = .{ @as(f32, @floatFromInt(k % 7)) / 7, 0.5, 1, 1 };
            vertices[k * 3 + 0] = .{ .position = .{ x, y, 0 }, .colour = colour };
            vertices[k * 3 + 1] = .{ .position = .{ x + 0.04, y, 0 }, .colour = colour };
            vertices[k * 3 + 2] = .{ .position = .{ x, y + 0.05, 0 }, .colour = colour };
        }
        const triangles = try device.createBuffer(.{ .kind = .vertex, .size = @sizeOf(@TypeOf(vertices)), .data = std.mem.asBytes(&vertices) });

        var looks: [2]rhi.Buffer = undefined;
        for (&looks, 0..) |*buffer, k| {
            var block: [64]f32 = @splat(0);
            block[0..4].* = if (k == 0) .{ 1, 0.5, 0, 0.5 } else .{ 0, 0.5, 1, 0.5 };
            buffer.* = try device.createBuffer(.{ .kind = .uniform, .size = @sizeOf(@TypeOf(block)), .data = std.mem.asBytes(&block) });
        }

        return .{
            .target = target,
            .plain = plain,
            .look = look,
            .triangles = triangles,
            .looks = looks,
            .dynamic_buffer = try device.createBuffer(.{ .kind = .vertex, .size = upload_bytes, .dynamic = true }),
            .static_buffer = try device.createBuffer(.{ .kind = .vertex, .size = upload_bytes }),
            .upload_texture = try device.createTexture(.{ .width = upload_texture_size, .height = upload_texture_size }),
            .gpa = gpa,
        };
    }

    /// One pass into the target, every triangle its own draw.
    fn record(self: *const Scene, list: *rhi.CommandList, comptime kind: FrameKind) !void {
        try list.beginPass(.{ .color = .{ .target = .{ .texture = self.target }, .clear_color = .{ 0, 0, 0, 1 } } });
        try list.setPipeline(self.plain);
        try list.setVertexBuffer(0, self.triangles, 0);
        for (0..draw_count) |k| {
            if (kind == .state_changes) {
                // A different pipeline, uniform block and vertex binding
                // before every draw: what an unsorted scene costs.
                try list.setPipeline(if (k % 2 == 0) self.plain else self.look);
                try list.setUniformBuffer(0, self.looks[k % 2]);
                try list.setVertexBuffer(0, self.triangles, 0);
            }
            try list.draw(.{ .vertex_count = 3, .first_vertex = @intCast(k * 3) });
        }
        try list.endPass();
    }

    /// Wait for the device: read the target back.
    fn finish(self: *const Scene, device: *rhi.Device) !void {
        const pixels = try device.readTexture(self.target, self.gpa);
        defer self.gpa.free(pixels);
        std.mem.doNotOptimizeAway(pixels[pixels.len / 2]);
    }
};

const FrameKind = enum { plain, state_changes };
const Wait = enum { submit, finish };

fn Frame(comptime kind: FrameKind, comptime wait: Wait) type {
    return struct {
        device: *rhi.Device,
        scene: *const Scene,
        bytes: u64 = 0,

        pub fn run(self: *@This()) !void {
            try self.scene.record(self.device.begin(), kind);
            try self.device.submit();
            if (wait == .finish) try self.scene.finish(self.device);
        }
    };
}

/// Recording only: the list is emptied by the next `begin`, never submitted.
const Recording = struct {
    device: *rhi.Device,
    scene: *const Scene,
    bytes: u64 = 0,

    pub fn run(self: *Recording) !void {
        const list = self.device.begin();
        try self.scene.record(list, .plain);
        std.mem.doNotOptimizeAway(list.commands().ptr);
        self.bytes = list.commands().len * @sizeOf(rhi.Command);
    }
};

const Readback = struct {
    device: *rhi.Device,
    scene: *const Scene,
    bytes: u64 = target_size * target_size * 4,

    pub fn run(self: *Readback) !void {
        try self.scene.finish(self.device);
    }
};

const UploadKind = enum { buffer_dynamic, buffer_static, texture };

fn Upload(comptime kind: UploadKind, comptime wait: Wait) type {
    return struct {
        device: *rhi.Device,
        scene: *const Scene,
        data: []const u8,
        bytes: u64 = upload_bytes,

        pub fn run(self: *@This()) !void {
            switch (kind) {
                .buffer_dynamic => try self.device.updateBuffer(self.scene.dynamic_buffer, 0, self.data),
                .buffer_static => try self.device.updateBuffer(self.scene.static_buffer, 0, self.data),
                .texture => try self.device.updateTexture(self.scene.upload_texture, self.data, 0),
            }
            if (wait == .finish) try self.scene.finish(self.device);
        }
    };
}

// The same two shaders in each language the backends read. The vertex stage
// passes a position and a colour through; `shaded` writes the colour, `look`
// writes the colour of the uniform block in slot 0.

const glsl_vertex =
    \\#version 330 core
    \\layout(location = 0) in vec3 position;
    \\layout(location = 1) in vec4 colour;
    \\out vec4 shade;
    \\void main() { gl_Position = vec4(position, 1.0); shade = colour; }
;
const glsl_shaded =
    \\#version 330 core
    \\in vec4 shade;
    \\out vec4 target;
    \\void main() { target = shade; }
;
const glsl_look =
    \\#version 330 core
    \\layout(std140) uniform Look { vec4 colour; };
    \\out vec4 target;
    \\void main() { target = colour; }
;

const hlsl_vertex =
    \\struct In { float3 position : ATTR0; float4 colour : ATTR1; };
    \\struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };
    \\Out main(In i) { Out o; o.position = float4(i.position, 1); o.colour = i.colour; return o; }
;
const hlsl_shaded =
    \\struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };
    \\float4 main(Out i) : SV_TARGET { return i.colour; }
;
const hlsl_look =
    \\cbuffer Look : register(b0) { float4 colour; };
    \\struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };
    \\float4 main(Out i) : SV_TARGET { return colour; }
;

// glslangValidator's output for the GLSL above, Vulkan 1.0.
const spirv_vertex: []const u32 = &.{
    0x07230203, 0x00010000, 0x000d000b, 0x0000001f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x0000001b,
    0x0000001d, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b,
    0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b,
    0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004,
    0x00040047, 0x00000012, 0x0000001e, 0x00000000, 0x00040047, 0x0000001b, 0x0000001e, 0x00000000,
    0x00040047, 0x0000001d, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001,
    0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006,
    0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c,
    0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e,
    0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006, 0x00000003, 0x00040020, 0x00000011,
    0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000001, 0x0004002b, 0x00000006,
    0x00000014, 0x3f800000, 0x00040020, 0x00000019, 0x00000003, 0x00000007, 0x0004003b, 0x00000019,
    0x0000001b, 0x00000003, 0x00040020, 0x0000001c, 0x00000001, 0x00000007, 0x0004003b, 0x0000001c,
    0x0000001d, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003d, 0x00000010, 0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000015,
    0x00000013, 0x00000000, 0x00050051, 0x00000006, 0x00000016, 0x00000013, 0x00000001, 0x00050051,
    0x00000006, 0x00000017, 0x00000013, 0x00000002, 0x00070050, 0x00000007, 0x00000018, 0x00000015,
    0x00000016, 0x00000017, 0x00000014, 0x00050041, 0x00000019, 0x0000001a, 0x0000000d, 0x0000000f,
    0x0003003e, 0x0000001a, 0x00000018, 0x0004003d, 0x00000007, 0x0000001e, 0x0000001d, 0x0003003e,
    0x0000001b, 0x0000001e, 0x000100fd, 0x00010038,
};
const spirv_shaded: []const u32 = &.{
    0x07230203, 0x00010000, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a,
    0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c,
    0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
};
const spirv_look: []const u32 = &.{
    0x07230203, 0x00010000, 0x0008000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x67726174, 0x00007465, 0x00040005, 0x0000000a, 0x6b6f6f4c, 0x00000000,
    0x00050006, 0x0000000a, 0x00000000, 0x6f6c6f63, 0x00007275, 0x00030005, 0x0000000c, 0x00000000,
    0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a, 0x00000002, 0x00050048,
    0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000c, 0x00000021, 0x00000000,
    0x00040047, 0x0000000c, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000002, 0x0000000a, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000002, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000002, 0x00000007, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f,
    0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011, 0x00000010, 0x0003003e,
    0x00000009, 0x00000011, 0x000100fd, 0x00010038,
};

// -------------------------------------------------------------------------
// An OpenGL context on a hidden window, for the GL backend
// -------------------------------------------------------------------------

const GlWindow = struct {
    window: *anyopaque,
    dc: *anyopaque,
    context: *anyopaque,
    opengl32: *anyopaque,

    const PixelFormat = extern struct {
        size: u16 = @sizeOf(PixelFormat),
        version: u16 = 1,
        flags: u32 = 0x4 | 0x20 | 0x1, // draw to window, OpenGL, double buffered
        pixel_type: u8 = 0, // RGBA
        color_bits: u8 = 32,
        rgb_bits_and_shifts: [6]u8 = @splat(0),
        alpha_bits_and_shift: [2]u8 = .{ 8, 0 },
        accum_bits: [5]u8 = @splat(0),
        depth_bits: u8 = 24,
        stencil_bits: u8 = 8,
        aux_buffers: u8 = 0,
        layer_type: u8 = 0,
        reserved: u8 = 0,
        masks: [3]u32 = @splat(0),
    };

    comptime {
        std.debug.assert(@sizeOf(PixelFormat) == 40);
    }

    const W = std.os.windows;
    extern "user32" fn CreateWindowExW(ex_style: u32, class: [*:0]const u16, title: [*:0]const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: ?*anyopaque, menu: ?*anyopaque, instance: ?*anyopaque, param: ?*anyopaque) callconv(.winapi) ?*anyopaque;
    extern "user32" fn DestroyWindow(window: *anyopaque) callconv(.winapi) W.BOOL;
    extern "user32" fn GetDC(window: *anyopaque) callconv(.winapi) ?*anyopaque;
    extern "user32" fn ReleaseDC(window: *anyopaque, dc: *anyopaque) callconv(.winapi) i32;
    extern "gdi32" fn ChoosePixelFormat(dc: *anyopaque, format: *const PixelFormat) callconv(.winapi) i32;
    extern "gdi32" fn SetPixelFormat(dc: *anyopaque, index: i32, format: *const PixelFormat) callconv(.winapi) W.BOOL;
    extern "gdi32" fn SwapBuffers(dc: *anyopaque) callconv(.winapi) W.BOOL;
    extern "opengl32" fn wglCreateContext(dc: *anyopaque) callconv(.winapi) ?*anyopaque;
    extern "opengl32" fn wglDeleteContext(context: *anyopaque) callconv(.winapi) W.BOOL;
    extern "opengl32" fn wglMakeCurrent(dc: ?*anyopaque, context: ?*anyopaque) callconv(.winapi) W.BOOL;
    extern "opengl32" fn wglGetProcAddress(name: [*:0]const u8) callconv(.winapi) ?*const anyopaque;
    extern "kernel32" fn GetModuleHandleA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*const anyopaque;

    /// A system class, so there is none to register; never shown.
    const static_class = [_:0]u16{ 'S', 'T', 'A', 'T', 'I', 'C' };
    const no_title = [_:0]u16{};

    fn init() !GlWindow {
        const window = CreateWindowExW(0, &static_class, &no_title, 0x80000000, 0, 0, target_size, target_size, null, null, null, null) orelse return error.NoWindow;
        errdefer _ = DestroyWindow(window);
        const dc = GetDC(window) orelse return error.NoWindow;
        const format: PixelFormat = .{};
        const index = ChoosePixelFormat(dc, &format);
        if (index == 0 or SetPixelFormat(dc, index, &format) == .FALSE) return error.NoPixelFormat;
        const context = wglCreateContext(dc) orelse return error.NoContext;
        errdefer _ = wglDeleteContext(context);
        if (wglMakeCurrent(dc, context) == .FALSE) return error.NoContext;
        return .{ .window = window, .dc = dc, .context = context, .opengl32 = GetModuleHandleA("opengl32.dll") orelse return error.NoContext };
    }

    fn deinit(self: *GlWindow) void {
        _ = wglMakeCurrent(null, null);
        _ = wglDeleteContext(self.context);
        _ = ReleaseDC(self.window, self.dc);
        _ = DestroyWindow(self.window);
    }

    fn hooks(self: *GlWindow) rhi.GlHooks {
        return .{ .context = self, .get_proc_address = getProcAddress, .swap_buffers = swapBuffers, .framebuffer_size = framebufferSize };
    }

    fn getProcAddress(context: *anyopaque, name: [*:0]const u8) ?rhi.GlProc {
        const self: *GlWindow = @ptrCast(@alignCast(context));
        // wglGetProcAddress answers for what came after 1.1, and some drivers
        // answer 1, 2, 3 or -1 for "not mine": those come from opengl32.dll.
        const found = wglGetProcAddress(name);
        const bad = switch (@intFromPtr(found)) {
            0, 1, 2, 3, std.math.maxInt(usize) => true,
            else => false,
        };
        const proc = if (bad) GetProcAddress(self.opengl32, name) else found;
        return @ptrCast(proc orelse return null);
    }

    fn swapBuffers(context: *anyopaque) void {
        const self: *GlWindow = @ptrCast(@alignCast(context));
        _ = SwapBuffers(self.dc);
    }

    fn framebufferSize(_: *anyopaque) [2]u32 {
        return .{ target_size, target_size };
    }
};

// -------------------------------------------------------------------------
// Timing and the fluxion-bench-v1 file
// -------------------------------------------------------------------------

const max_rounds = 64;
const min_round_ns = 30 * std.time.ns_per_ms;

const Options = struct {
    out_path: ?[]const u8 = null,
    only: ?[]const u8 = null,
    rounds: usize = 9,
};

/// How a case's figures are worked out from its per-operation time.
const Per = struct {
    /// Things done per operation, for `<unit_name>` a second. Zero: none.
    units: u64 = 0,
    unit_name: []const u8 = "",
};

const Result = struct {
    name: []const u8,
    ns_median: u64,
    ns_p95: u64,
    iters: u64,
    bytes: u64,
    per: Per,
    /// What one state change (pipeline, uniform block and vertex binding)
    /// cost over a plain draw, against the matching plain case. Null: none.
    state_change_ns: ?f64 = null,
};

const Bench = struct {
    io: Io,
    arena: Allocator,
    out: *Io.Writer,
    options: Options,
    results: std.ArrayList(Result) = .empty,
    /// "backend: renderer" of each device opened.
    gpus: std.ArrayList([]const u8) = .empty,
    /// Backends that would not open, and why.
    skipped: std.ArrayList([]const u8) = .empty,

    fn header(self: *Bench) !void {
        try self.out.print("{s:<44}{s:>12}{s:>12}{s:>8}{s:>16}\n", .{ "case", "median", "p95", "spread", "rate" });
    }

    /// Times `case.run()`: once to warm up and size a round, then `rounds`
    /// rounds of at least 30 ms each. The result is per operation.
    fn run(self: *Bench, name: []const u8, case: anytype, per: Per) !void {
        if (self.options.only) |o| if (std.mem.indexOf(u8, name, o) == null) return;
        const start = Io.Timestamp.now(self.io, .awake);
        try case.run();
        const once = @max(nanosSince(self.io, start), 1);
        const reps: u64 = @max(1, min_round_ns / once);

        var samples: [max_rounds]u64 = undefined;
        const rounds = self.options.rounds;
        for (samples[0..rounds]) |*sample| {
            const t = Io.Timestamp.now(self.io, .awake);
            for (0..reps) |_| try case.run();
            sample.* = nanosSince(self.io, t) / reps;
        }
        std.mem.sort(u64, samples[0..rounds], {}, std.sort.asc(u64));
        const p95_index = @min(rounds - 1, (rounds * 95 + 99) / 100 - 1);
        const r: Result = .{
            .name = name,
            .ns_median = @max(samples[rounds / 2], 1),
            .ns_p95 = samples[p95_index],
            .iters = reps * rounds,
            .bytes = case.bytes,
            .per = per,
        };
        try self.results.append(self.arena, r);
        try self.print(r);
    }

    /// The last case, a state-change one, against the plain case `plain`.
    fn addStateChangeCost(self: *Bench, plain: []const u8) void {
        if (self.results.items.len == 0) return;
        const last = &self.results.items[self.results.items.len - 1];
        if (std.mem.indexOf(u8, last.name, "state-changes") == null) return;
        for (self.results.items) |r| if (std.mem.eql(u8, r.name, plain)) {
            const extra = @as(f64, @floatFromInt(last.ns_median)) - @as(f64, @floatFromInt(r.ns_median));
            last.state_change_ns = extra / draw_count;
        };
    }

    fn print(self: *Bench, r: Result) !void {
        try self.out.print("{s:<44}{d:>9.3} ms{d:>9.3} ms{d:>7.1}%", .{
            r.name, ms(r.ns_median), ms(r.ns_p95), spreadPct(r),
        });
        if (r.per.units != 0) try self.out.print("{d:>14.0} {s}", .{ rate(r), r.per.unit_name });
        if (r.per.units == 0 and r.bytes != 0) try self.out.print("{d:>14.3} GB/s", .{gbPerSecond(r)});
        try self.out.writeAll("\n");
        try self.out.flush();
    }

    fn finish(self: *Bench, gpa: Allocator) !void {
        const path = self.options.out_path orelse return;
        var j: Io.Writer.Allocating = .init(gpa);
        defer j.deinit();
        const w = &j.writer;
        try w.print("{{\"schema\": \"fluxion-bench-v1\", \"lib\": \"{s}\", \"machine\": {{\"cpu\": \"{s}\", \"arch\": \"{s}\", \"os\": \"{s}\", \"gpus\": [", .{
            lib_name, builtin.cpu.model.name, @tagName(builtin.cpu.arch), @tagName(builtin.os.tag),
        });
        for (self.gpus.items, 0..) |gpu, k| {
            if (k != 0) try w.writeAll(", ");
            try writeJsonString(w, gpu);
        }
        try w.writeAll("], \"skipped\": [");
        for (self.skipped.items, 0..) |s, k| {
            if (k != 0) try w.writeAll(", ");
            try writeJsonString(w, s);
        }
        try w.print("]}}, \"optimize\": \"{s}\", \"rounds\": {d},\n \"results\": [\n", .{ @tagName(builtin.mode), self.options.rounds });
        for (self.results.items, 0..) |r, k| {
            try w.print("  {{\"lib\": \"{s}\", \"case\": \"{s}\", \"better\": \"lower\", \"ns_median\": {d}, \"ns_p95\": {d}, \"bytes\": {d}, \"iters\": {d}, \"extra\": {{\"spread_pct\": {d:.2}", .{
                lib_name, r.name, r.ns_median, r.ns_p95, r.bytes, r.iters, spreadPct(r),
            });
            if (r.per.units != 0) try w.print(", \"{s}\": {d:.0}, \"ns_per_unit\": {d:.1}", .{ r.per.unit_name, rate(r), @as(f64, @floatFromInt(r.ns_median)) / @as(f64, @floatFromInt(r.per.units)) });
            if (r.bytes != 0) try w.print(", \"gb_s\": {d:.3}", .{gbPerSecond(r)});
            if (r.state_change_ns) |ns| try w.print(", \"state_change_ns\": {d:.1}", .{ns});
            try w.print("}}}}{s}\n", .{if (k + 1 < self.results.items.len) "," else ""});
        }
        try w.writeAll(" ]}\n");
        try Io.Dir.cwd().writeFile(self.io, .{ .sub_path = path, .data = j.written() });
        try self.out.print("wrote {s}\n", .{path});
    }
};

fn writeJsonString(w: *Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"', '\\' => try w.print("\\{c}", .{ch}),
        0...0x1f => try w.print("\\u{x:0>4}", .{ch}),
        else => try w.writeByte(ch),
    };
    try w.writeByte('"');
}

fn nanosSince(io: Io, start: Io.Timestamp) u64 {
    const elapsed = start.durationTo(Io.Timestamp.now(io, .awake));
    return @intCast(elapsed.nanoseconds);
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

fn spreadPct(r: Result) f64 {
    const median: f64 = @floatFromInt(r.ns_median);
    return 100 * (@as(f64, @floatFromInt(r.ns_p95)) - median) / median;
}

fn rate(r: Result) f64 {
    return @as(f64, @floatFromInt(r.per.units)) / (@as(f64, @floatFromInt(r.ns_median)) / 1e9);
}

fn gbPerSecond(r: Result) f64 {
    return @as(f64, @floatFromInt(r.bytes)) / @as(f64, @floatFromInt(r.ns_median));
}

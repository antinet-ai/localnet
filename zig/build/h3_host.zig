//! H3's host checks: Metal geometry and schedule, no GPU.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/geometry_test.zig"), .target = target, .imports = &.{.{ .name = "core", .module = core }} });
    const filter = b.option([]const u8, "h3-filter", "Run one H3 host regression");
    const cases = b.addTest(.{ .root_module = root, .filters = if (filter) |f| &.{f} else &.{} });
    const run = b.addRunArtifact(cases);
    b.step("test-h3-geometry", "H3 host admission and schedule regression fixtures").dependOn(&run.step);
    test_step.dependOn(&run.step);
    if (target.result.os.tag != .macos) return;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    metal.linkFramework("Metal", .{});
    metal.linkFramework("Foundation", .{});
    metal.linkFramework("IOSurface", .{});
    metal.linkSystemLibrary("objc", .{});
    @import("h3_image_encoder.zig").compileHost(b, target, metal);
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") });
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "h3_kernels", .module = kernels }, .{ .name = "gpu_turn", .module = b.createModule(.{ .root_source_file = b.path("zig/src/server/gpu_turn.zig"), .target = target, .optimize = .Debug }) } };
    const model = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/h3.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = imports });
    const tool = b.addExecutable(.{ .name = "tf-h3-host-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_dit.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "h3", .module = model }, .{ .name = "metal", .module = metal } } }) });
    const picture_tool = b.addExecutable(.{ .name = "tf-h3-image-host-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_image.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "h3", .module = model }, .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core } } }) });
    const compile = b.step("compile-h3-host", "Compile the actual H3 tools (tf-h3-dit, tf-h3-image) without compiling or executing shaders");
    compile.dependOn(&tool.step);
    compile.dependOn(&picture_tool.step);
    const modulation = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/modulation.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "h3_kernels", .module = kernels } } });
    const rounding = b.addRunArtifact(b.addTest(.{ .root_module = modulation, .filters = &.{"modulation bf16:"} }));
    b.step("test-h3-modulation-bf16", "H3's host bf16 rounding against the copy it replaced, no GPU").dependOn(&rounding.step);
    test_step.dependOn(&rounding.step);
    const block = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/block.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = imports });
    const bands = b.addRunArtifact(b.addTest(.{ .root_module = block, .filters = &.{"h3 gemm:"} }));
    b.step("test-h3-gemm", "H3's transformer products in 64-tile bands against MLX's band of 4, on the GPU").dependOn(&bands.step);
    test_step.dependOn(&bands.step);
    const ahead = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/read_ahead.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const read_test = b.addTest(.{ .root_module = ahead });
    const read_step = b.step("test-h3-read-ahead", "H3 whole-shard and tensor-range reads, truncated or missing files, and prefetch disabled");
    for ([_][]const u8{ "16", "0" }) |count| {
        const reads = b.addRunArtifact(read_test);
        reads.setEnvironmentVariable("TF_LOAD_PREFETCH", count);
        read_step.dependOn(&reads.step);
    }
    test_step.dependOn(read_step);
}

/// The core module for H3's checkpoint reader (h3/checkpoint.zig).
pub fn coreModule(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
}

/// H3's clip and picture tools share the maintained Metal family and core checkpoint reader.
pub fn metalTools(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module) void {
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const model = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/h3.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "h3_kernels", .module = kernels }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "gpu_turn", .module = b.createModule(.{ .root_source_file = b.path("zig/src/server/gpu_turn.zig"), .target = target, .optimize = optimize }) } } });
    for ([_]struct { name: []const u8, file: []const u8, about: []const u8 }{
        .{ .name = "tf-h3-dit", .file = "h3_dit.zig", .about = "FastH3's Metal transformer against a case file: velocities, every step, timings" },
        .{ .name = "tf-h3-image", .file = "h3_image.zig", .about = "MiniMax-H3-Image's Metal transformer on a picture case: six distilled steps, teacher-forced and gated" },
    }) |tool| {
        const exe = b.addExecutable(.{ .name = tool.name, .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/{s}", .{tool.file})), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "h3", .module = model }, .{ .name = "core", .module = core } } }) });
        b.step(tool.name, tool.about).dependOn(&b.addInstallArtifact(exe, .{}).step);
    }
}

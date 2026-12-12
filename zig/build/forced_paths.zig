const std = @import("std");
const Build = std.Build;

pub fn hosts(b: *Build, test_step: *Build.Step, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const umbrella = b.step("test-forced-path-host", "Run the complete host suite and generated forced-path coverage");
    umbrella.dependOn(test_step);

    const table_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/forced_path_switches_test.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    const table_run = b.addRunArtifact(table_tests);
    const table_step = b.step("test-forced-path-table-host", "Parse every generated strict environment literal");
    table_step.dependOn(&table_run.step);
    test_step.dependOn(table_step);

    const orchestrator = b.addSystemCommand(&.{ "python3", "-m", "unittest", "-v", "forced_path_switches_test", "forced_path_serve_test", "forced_path_cache_test" });
    orchestrator.setCwd(b.path("tools/zig"));
    orchestrator.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    orchestrator.has_side_effects = true;
    const orchestrator_step = b.step("test-forced-path-orchestrator-host", "Check generation and exact native orchestration without devices");
    orchestrator_step.dependOn(&orchestrator.step);
    test_step.dependOn(orchestrator_step);

    const drift = b.addSystemCommand(&.{ "python3", "tools/zig/forced_path_switches.py", "--check" });
    drift.setCwd(b.path("."));
    drift.has_side_effects = true;
    const drift_step = b.step("test-forced-path-generator-host", "Reject stale generated switch tables");
    drift_step.dependOn(&drift.step);
    test_step.dependOn(drift_step);
}

fn deviceRoot(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, path: []const u8, backend: []const u8, shared_switches: ?*Build.Module) *Build.Module {
    const selected = b.addOptions();
    selected.addOption([]const u8, "name", backend);
    const switches = shared_switches orelse b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target });
    const root = b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "forced_path_switches", .module = switches }},
    });
    root.addOptions("forced_path_backend", selected);
    return root;
}

fn deviceTarget(b: *Build, family: []const u8, backend: []const u8, root: *Build.Module, server: *Build.Step.Compile) *Build.Step {
    const exe = b.addExecutable(.{ .name = b.fmt("tf-{s}-forced-path-{s}", .{ family, backend }), .root_module = root });
    const compile = b.step(b.fmt("compile-{s}-forced-path-{s}", .{ family, backend }), b.fmt("Compile the real {s} forced-path runner without device execution", .{backend}));
    compile.dependOn(&exe.step);
    const run = b.addSystemCommand(&.{"python3"});
    run.setCwd(b.path("."));
    run.addFileArg(b.path("tools/zig/forced_path_serve.py"));
    run.addArgs(&.{ "--family", family, "--backend", backend, "--table" });
    run.addFileArg(b.path(b.fmt("tools/zig/forced_path_{s}.json", .{family})));
    run.addArg("--device-root");
    run.addArtifactArg(exe);
    run.addArg("--binary");
    run.addArtifactArg(server);
    run.addArg("--checkpoint");
    run.addPassthruArgs();
    const step = b.step(b.fmt("device-{s}-{s}", .{ family, backend }), b.fmt("Sweep every generated {s}/{s} arm; pass checkpoint after --", .{ family, backend }));
    step.dependOn(&run.step);
    return step;
}

fn metalImports(root: *Build.Module, mods: anytype) void {
    root.addImport("forced_inkling_device", mods.engine);
    root.addImport("forced_qwen_device", mods.engine);
    mods.engine.addImport("forced_path_switches", root.import_table.get("forced_path_switches").?);
    root.addImport("metal", mods.metal);
    root.addImport("core", mods.engine);
    root.addImport("lanes", mods.lanes);
    root.addImport("kernel_sources", mods.sources);
    for (mods.engine.import_table.keys()) |name| {
        if (!std.mem.eql(u8, name, "core")) root.addImport(name, mods.engine.import_table.get(name).?);
    }
}

pub fn metalDevices(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: anytype, server: *Build.Step.Compile) void {
    const switches = b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target });
    const qwen = deviceRoot(b, target, optimize, "zig/qwen35_forced_path_device.zig", "metal", switches);
    metalImports(qwen, mods);
    const inkling = deviceRoot(b, target, optimize, "zig/inkling2_forced_path_device.zig", "metal", switches);
    metalImports(inkling, mods);
    _ = deviceTarget(b, "qwen35", "metal", qwen, server);
    _ = deviceTarget(b, "inkling2", "metal", inkling, server);
}

/// Analyze the real entry points outside std.testing; no GPU/framework call runs.
pub fn compileMetal(b: *Build, target: Build.ResolvedTarget, mods: anytype) void {
    const root = deviceRoot(b, target, .debug, "zig/forced_path_metal_compile.zig", "metal", null);
    metalImports(root, mods);
    const object = b.addObject(.{ .name = "forced-path-metal", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-forced-path-metal-host", "Compile actual Metal forced-path entry points without linking or devices").dependOn(&object.step);
}

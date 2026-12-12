const std = @import("std");
pub fn addImports(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    addImportsAt(b, m, target, .Debug);
}
pub fn addImportsAt(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const core = m.import_table.get("core").?;
    const tokenizer = core.import_table.get("tokenizer").?;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const json = b.createModule(.{ .root_source_file = b.path("zig/src/server/json.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const fixtures = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/fixtures/serve/fixtures.zig"), .target = target, .optimize = optimize });
    const serve = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/serve/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "json", .module = json }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "lanes", .module = lanes }, .{ .name = "dsv41_serve_fixtures", .module = fixtures } } });
    m.addImport("lanes", lanes);
    m.addImport("json", json);
    m.addImport("tokenizer", tokenizer);
    m.addImport("dsv41_serve", serve);
    m.addImport("sessions", if (m.import_table.get("kv")) |kv| kv.import_table.get("sessions").? else @import("sessions.zig").module(b, target, optimize));
    m.addImport("engine_api", b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} }));
}

/// lnet-dsv41, the native server over the DeepSeek lane `engine`, its own modules at `optimize`.
pub fn serverOn(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: *std.Build.Module) *std.Build.Step.Compile {
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", @import("../../build.zig.zon").version);
    build_options.addOption(bool, "is_release", false);
    build_options.addOption(bool, "slide_test_hooks", false);
    const name = "lnet-dsv41";
    const api = engine.import_table.get("engine_api").?;
    const tokenizer = engine.import_table.get("tokenizer").?;
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const cli = @import("checkpoint_cli.zig").module(b, target, optimize, null, engine, engine.import_table.get("core").?);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = engine.import_table.get("core").? }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engine }, .{ .name = "checkpoint_cli", .module = cli } },
    });
    m.addImport("lanes", engine.import_table.get("lanes").?);
    m.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    m.addImport("qwen4_release", @import("server.zig").qwen4Release(b, m, target, optimize));
    m.addOptions("build_options", build_options);
    // the server's json and the family's text side share the engine's serving module (one `dsv41_serve`)
    m.addImport("json", engine.import_table.get("dsv41_serve").?.import_table.get("json").?);
    m.addImport("dsv41_serve", engine.import_table.get("dsv41_serve").?);
    m.addImport("dsv41_chat", engine.import_table.get("dsv41_serve").?);
    m.addImport("uocr_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/uocr/chat.zig"), .target = target, .optimize = optimize }));
    m.addImport("ernie5_5_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/chat.zig"), .target = target, .optimize = optimize }));
    // the server's Drama voice catalog reads the prompt builder; this engine set has no drama3 family to share
    m.addImport("drama_prompt", b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/prompt.zig"), .target = target, .optimize = optimize }));
    // likewise ZONOS3's request side, which tells its release folder by its files
    m.addImport("zonos_request", b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/request.zig"), .target = target, .optimize = optimize }));
    const exe = b.addExecutable(.{ .name = name, .root_module = m });
    _ = exe.getEmittedBin();
    return exe;
}

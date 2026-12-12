//! The checkpoint subcommands' module: `models`, `info` and `pull` over the native engines.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, engines_mod: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{ .{ .name = "native_engines", .module = engines_mod }, @import("exlr8.zig").cliImport(b, target, optimize, core), .{ .name = "core", .module = core } } });
    const glm_check = engines_mod.import_table.get("lnet") orelse b.createModule(.{ .root_source_file = b.path("zig/src/glm_tfq3_check.zig"), .target = target, .optimize = optimize });
    cli.addImport("glm_tfq3_check", glm_check);
    return cli;
}

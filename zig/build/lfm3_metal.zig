//! The two names the LFM3 admission (config.zig, weights.zig) imports, for the Metal engine module.
const std = @import("std");

/// `rope_freq` and `safetensors` over the engine's own exports.
pub fn addImports(b: *std.Build, engine: *std.Build.Module) void {
    const core: []const std.Build.Module.Import = &.{.{ .name = "core", .module = engine }};
    engine.addImport("safetensors", b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/safetensors_names.zig"), .imports = core }));
}

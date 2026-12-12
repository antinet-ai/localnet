const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("dsv41-assets", "Install the DeepSeek token-map generator");
    const token_map = b.addExecutable(.{ .name = "tf-dsv41-token-map", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/dsv41_token_map.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    }) });
    step.dependOn(&b.addInstallArtifact(token_map, .{}).step);
}

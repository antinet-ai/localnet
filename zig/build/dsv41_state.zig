const std = @import("std");
pub fn steps(b: *std.Build) void {
    const state = @import("dsv41_shared.zig").module(b, b.graph.host, "kv_state.zig");
    b.step("test-dsv41-state", "Shared KV transactions and state seam regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = state })).step);
}

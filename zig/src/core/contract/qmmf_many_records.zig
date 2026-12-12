//! Grouped NVFP4 geometry and its registers on the five release SMs, measured by the full kernel contract on a GB10.
const std = @import("std");
const registry = @import("registry.zig");
fn regsFor(bm: u32, cluster: bool) [5]u32 {
    if (cluster) return switch (bm) {
        16 => .{ 0, 0, 0, 56, 56 },
        32 => .{ 0, 0, 0, 65, 65 },
        else => .{ 0, 0, 0, 88, 88 },
    };
    return switch (bm) {
        16 => .{ 96, 96, 117, 56, 56 },
        32 => .{ 113, 113, 128, 80, 80 },
        else => .{ 155, 155, 178, 88, 88 },
    };
}

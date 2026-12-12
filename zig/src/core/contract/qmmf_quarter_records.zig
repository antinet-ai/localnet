//! BF16 16-column quarter tiles and grouped BF16 quarter launches on CUDA (qmmf.cu), 64 threads, 16384 B dynamic smem.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(regs: [5]u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = 0, .bound = 64 };
    return out;
}

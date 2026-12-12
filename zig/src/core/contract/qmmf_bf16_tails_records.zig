//! QMMF BF16 narrow/prompt tail launch geometry and nvcc 13.0 receipts; later compiler receipts remain pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(bound: u32, regs: [5]u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = 0, .bound = bound };
    return out;
}

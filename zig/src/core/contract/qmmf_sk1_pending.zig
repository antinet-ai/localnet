//! Physical SK1 receipts from nvcc 13.0 on sm_12x; later compilers remain pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(comptime regs: u32) [5]limits.Usage {
    const off: limits.Usage = .{ .regs = 0, .static = 0 };
    const on: limits.Usage = .{ .regs = regs, .static = 0, .bound = 128 };
    return .{ off, off, off, on, on };
}

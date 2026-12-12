//! Ripple's DFlash2 draft attention (64 KiB dynamic shared) and top-32 (1,024 threads) on CUDA: their served launches.
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const zero: limits.Usage = .{ .regs = 0, .static = 0, .bound = 0 };

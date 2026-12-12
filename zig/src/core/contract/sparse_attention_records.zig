//! sparse_attention.cu's launch: rows over listed keys, a block a (row, key head), every SM (nvcc 13.0 and 13.2 alike).
const std = @import("std");
const registry = @import("registry.zig");
const use: @import("limits.zig").Usage = .{ .regs = 168, .static = 0, .bound = 128 };

//! Nemotron's pocket launches (nemotron_ops.cu): relu^2 up into act rows, down into the shared expert's slot.
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda_132 = [_]registry.Override{
    .{ .name = "nemotron_ops tf_pocket_in", .usage = .{ .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 } } },
};

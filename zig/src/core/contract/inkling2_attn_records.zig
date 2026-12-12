//! Inkling 2's inkling2_attn, inkling2_pattn images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda_132 = [_]registry.Override{
    .{ .name = "inkling2_attn tf_ink2_attn", .usage = .{ .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 202, .static = 34816, .bound = 128 }, .{ .regs = 202, .static = 34816, .bound = 128 } } },
};
/// nvcc 13.3 matches the 13.2 override for these launches.
pub const cuda_133 = cuda_132;

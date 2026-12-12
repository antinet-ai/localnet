//! Inkling 2's inkling2_ops, inkling2_rows images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");

/// nvcc 13.0's usage (nvcc -cubin per SM at the images' flags), the compiler of the release fatbins; 13.2 pending.
pub const cuda_132 = [_]registry.Override{};
/// The 64x16 prompt kernel's fixed source: sm_121 measured live by nvcc 13.0.88 (161 registers); other SMs pending.
const prompt_64x16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 161, .static = 20480, .bound = 256 };
    break :blk usage;
};
/// Decode row-dot tiles: sm_121 measured live by nvcc 13.0.88 (57 and 59 registers); other SMs pending.
const rowdot_rows16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 57, .static = 16384, .bound = 256 };
    break :blk usage;
};
const rowdot_rows16_bf16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 59, .static = 16384, .bound = 256 };
    break :blk usage;
};
pub const cuda_133 = [_]registry.Override{
    .{ .name = "inkling2 ops tf_ink2_mix", .usage = .{ .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 } } },
    .{ .name = "inkling2 ops tf_ink2_rowdot", .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } } },
    .{ .name = "inkling2 ops tf_ink2_rowdot_tiles", .usage = .{ .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 114, .static = 24576, .bound = 256 }, .{ .regs = 114, .static = 24576, .bound = 256 } } },
    .{ .name = "inkling2 ops tf_ink2_prompt_tail", .usage = .{ .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 23, .static = 0, .bound = 32 }, .{ .regs = 23, .static = 0, .bound = 32 } } },
};

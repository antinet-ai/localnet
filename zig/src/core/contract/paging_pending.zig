//! The paging launches #935 adds, their records measured on nvcc 13.0 from every SM's image.
const std = @import("std");
const registry = @import("registry.zig");
pub const cuda_132 = [_]@import("registry.zig").Override{
    .{ .name = "paging tf_paged_attn_prompt_pair_128_g6", .usage = .{ .{ .regs = 93, .static = 42496, .bound = 192 }, .{ .regs = 104, .static = 42496, .bound = 192 }, .{ .regs = 104, .static = 42496, .bound = 192 }, .{ .regs = 118, .static = 42496, .bound = 192 }, .{ .regs = 118, .static = 42496, .bound = 192 } } },
    .{ .name = "paging tf_nemo_attn_chunk_segs", .usage = .{ .{ .regs = 78, .static = 45568, .bound = 256 }, .{ .regs = 97, .static = 45568, .bound = 256 }, .{ .regs = 97, .static = 45568, .bound = 256 }, .{ .regs = 118, .static = 45568, .bound = 256 }, .{ .regs = 118, .static = 45568, .bound = 256 } } },
    .{ .name = "paging tf_nemo_attn_merge_segs", .usage = .{ .{ .regs = 32, .static = 8192, .bound = 256 }, .{ .regs = 39, .static = 8192, .bound = 256 }, .{ .regs = 39, .static = 8192, .bound = 256 }, .{ .regs = 35, .static = 8192, .bound = 256 }, .{ .regs = 35, .static = 8192, .bound = 256 } } },
};

/// The paging launch nvcc 13.3 compiles differently from 13.2, from every SM's image.
pub const cuda_133 = [_]@import("registry.zig").Override{
    .{ .name = "paging tf_paged_attn_prompt_pair_128_g6", .usage = .{ .{ .regs = 93, .static = 42496, .bound = 192 }, .{ .regs = 104, .static = 42496, .bound = 192 }, .{ .regs = 104, .static = 42496, .bound = 192 }, .{ .regs = 115, .static = 42496, .bound = 192 }, .{ .regs = 115, .static = 42496, .bound = 192 } } },
    .{ .name = "paging tf_nemo_attn_merge_segs", .usage = .{ .{ .regs = 32, .static = 8192, .bound = 256 }, .{ .regs = 39, .static = 8192, .bound = 256 }, .{ .regs = 39, .static = 8192, .bound = 256 }, .{ .regs = 34, .static = 8192, .bound = 256 }, .{ .regs = 34, .static = 8192, .bound = 256 } } },
};

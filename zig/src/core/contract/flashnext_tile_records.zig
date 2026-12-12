//! Flash Next's new tiles' CUDA records, decode's indexer and one-buffer attention among them: nvcc 13.0, 13.2, 13.3.
const registry = @import("registry.zig");
pub const cuda_132 = [_]registry.Override{
    .{ .name = "flashnext_fact factored prompt matmul 64x128", .usage = .{ .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 } } },
    .{ .name = "flashnext_fexp factored experts down", .usage = .{ .{ .regs = 136, .static = 0, .bound = 256 }, .{ .regs = 136, .static = 0, .bound = 256 }, .{ .regs = 136, .static = 0, .bound = 256 }, .{ .regs = 120, .static = 0, .bound = 256 }, .{ .regs = 120, .static = 0, .bound = 256 } } },
    .{ .name = "flashnext_batch fn_gdn_chain_tpr", .usage = .{ .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 152, .static = 0, .bound = 256 }, .{ .regs = 152, .static = 0, .bound = 256 } } },
    .{ .name = "flashnext_attn qsa_tile scores", .usage = .{ .{ .regs = 222, .static = 16384, .bound = 256 }, .{ .regs = 222, .static = 16384, .bound = 256 }, .{ .regs = 222, .static = 16384, .bound = 256 }, .{ .regs = 224, .static = 16384, .bound = 256 }, .{ .regs = 224, .static = 16384, .bound = 256 } } },
    .{ .name = "flashnext_hc fn_hc_mix_h", .usage = .{ .{ .regs = 27, .static = 1024, .bound = 256 }, .{ .regs = 27, .static = 1024, .bound = 256 }, .{ .regs = 27, .static = 1024, .bound = 256 }, .{ .regs = 38, .static = 1024, .bound = 256 }, .{ .regs = 38, .static = 1024, .bound = 256 } } },
    .{ .name = "route_rows tf_route_logits_wide", .usage = .{ .{ .regs = 47, .static = 0, .bound = 256 }, .{ .regs = 47, .static = 0, .bound = 256 }, .{ .regs = 47, .static = 0, .bound = 256 }, .{ .regs = 58, .static = 0, .bound = 256 }, .{ .regs = 58, .static = 0, .bound = 256 } } },
};

/// nvcc 13.3's records where it compiles these tiles differently from 13.2.
pub const cuda_133 = [_]registry.Override{
    .{ .name = "flashnext_attn fn_attn_fused", .usage = .{ .{ .regs = 118, .static = 640, .bound = 128 }, .{ .regs = 118, .static = 640, .bound = 128 }, .{ .regs = 118, .static = 640, .bound = 128 }, .{ .regs = 122, .static = 640, .bound = 128 }, .{ .regs = 122, .static = 640, .bound = 128 } } },
};

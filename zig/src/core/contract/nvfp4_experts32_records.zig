//! tf_nvfp4_decode32_*, tf_nvfp4_prompt32_* and the nz5 entries (nvfp4_experts32.cu): block 32, nvcc 13.0, five SMs.
const registry = @import("registry.zig");

pub const cuda_133 = [_]registry.Override{
    .{ .name = "nvfp4_experts32 tf_nvfp4_prompt32_swiglu", .usage = .{ .{ .regs = 252, .static = 0, .bound = 128 }, .{ .regs = 252, .static = 0, .bound = 128 }, .{ .regs = 252, .static = 0, .bound = 128 }, .{ .regs = 225, .static = 0, .bound = 128 }, .{ .regs = 225, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_prompt32_down", .usage = .{ .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_nz5_decode32_swiglu", .usage = .{ .{ .regs = 127, .static = 0, .bound = 128 }, .{ .regs = 127, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 125, .static = 0, .bound = 128 }, .{ .regs = 125, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_f32", .usage = .{ .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_bf16", .usage = .{ .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_nz5_prompt32_swiglu", .usage = .{ .{ .regs = 253, .static = 0, .bound = 128 }, .{ .regs = 253, .static = 0, .bound = 128 }, .{ .regs = 253, .static = 0, .bound = 128 }, .{ .regs = 226, .static = 0, .bound = 128 }, .{ .regs = 226, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts32 tf_nvfp4_nz5_prompt32_down", .usage = .{ .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 154, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 } } },
};

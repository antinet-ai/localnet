//! fn_int4's launches: each SM's cubin usage from nvcc 13.0 (13.0.88), the release compiler; 13.3's in cuda_133.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

/// The group AutoGPTQ stores and the kernel reads.
pub const group = 128;
/// The prompt kernel's dynamic shared memory: 2 stages of (64 rows, 16 n8 tiles, one matrix).
pub const prompt_down_smem = 49664;
/// The routed gate/up's: 3 stages of (64 rows, 16 n8 tiles, two matrices).
pub const prompt_gu_smem = 99840;

fn kernel(comptime nt: usize, comptime mt: usize, comptime mats: usize, comptime epi: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN10tf_fn_int411int4_kernelILi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi", .{ group, nt, mt, mats, epi });
}

fn prompt(comptime mats: usize, comptime epi: usize, comptime st: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN10tf_fn_int418int4_prompt_kernelILi{d}ELi{d}ELi{d}ELi2ELi4ELi2ELi4ELi{d}EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi", .{ group, mats, epi, st });
}

/// What the loader launches: a warp a unit (128 threads) for int4_kernel, a block a 64-row item (256) for the prompts.
pub const cuda_133 = [_]registry.Override{
    .{ .name = "fn_int4 gate-up SwiGLU nt 1 mt 1", .usage = .{ .{ .regs = 141, .static = 0, .bound = 128 }, .{ .regs = 141, .static = 0, .bound = 128 }, .{ .regs = 141, .static = 0, .bound = 128 }, .{ .regs = 150, .static = 0, .bound = 128 }, .{ .regs = 150, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 gate-up SwiGLU nt 4 mt 1", .usage = .{ .{ .regs = 246, .static = 0, .bound = 128 }, .{ .regs = 246, .static = 0, .bound = 128 }, .{ .regs = 246, .static = 0, .bound = 128 }, .{ .regs = 252, .static = 0, .bound = 128 }, .{ .regs = 252, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 gate-up SwiGLU nt 1 mt 2", .usage = .{ .{ .regs = 226, .static = 0, .bound = 128 }, .{ .regs = 226, .static = 0, .bound = 128 }, .{ .regs = 226, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down fp32 nt 1 mt 1", .usage = .{ .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down fp32 nt 2 mt 1", .usage = .{ .{ .regs = 126, .static = 0, .bound = 128 }, .{ .regs = 139, .static = 0, .bound = 128 }, .{ .regs = 139, .static = 0, .bound = 128 }, .{ .regs = 148, .static = 0, .bound = 128 }, .{ .regs = 148, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down fp32 nt 2 mt 2", .usage = .{ .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down bf16 nt 1 mt 1", .usage = .{ .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 118, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down bf16 nt 2 mt 1", .usage = .{ .{ .regs = 126, .static = 0, .bound = 128 }, .{ .regs = 139, .static = 0, .bound = 128 }, .{ .regs = 139, .static = 0, .bound = 128 }, .{ .regs = 148, .static = 0, .bound = 128 }, .{ .regs = 148, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down bf16 nt 1 mt 2", .usage = .{ .{ .regs = 198, .static = 0, .bound = 128 }, .{ .regs = 198, .static = 0, .bound = 128 }, .{ .regs = 198, .static = 0, .bound = 128 }, .{ .regs = 187, .static = 0, .bound = 128 }, .{ .regs = 187, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 down bf16 nt 2 mt 2", .usage = .{ .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 227, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 } } },
    .{ .name = "fn_int4 prompt down fp32", .usage = .{ .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 126, .static = 512, .bound = 256 }, .{ .regs = 126, .static = 512, .bound = 256 } } },
    .{ .name = "fn_int4 prompt down bf16", .usage = .{ .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 152, .static = 512, .bound = 256 }, .{ .regs = 126, .static = 512, .bound = 256 }, .{ .regs = 126, .static = 512, .bound = 256 } } },
};

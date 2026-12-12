//! Mul1 4-bit prompt GEMMs, fused rot_in, and FIXED_K2=8 grouped decode on CUDA (exl3_experts.cu).
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(regs: [5]u32, static: u32, bound: u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = static, .bound = bound };
    return out;
}
